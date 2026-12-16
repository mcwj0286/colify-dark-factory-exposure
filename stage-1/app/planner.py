"""Stage 1 Exposure patch planner (pure Python 3.12 stdlib, zero external imports).

Exports:
- `baseline_starting_policy(...)`: exact Spec §14 Control reference policy.
- `build_plan(...)`: production optimization solver combining:
    1. Net-safe multi-advisory version selection (preferring newest safe release).
    2. Empirical-Bayes age-conditioned exploitation survival hazard.
    3. Exact (H+1)-node rolling-horizon min-cost assignment via Reverse-Pull
       Johnson-potential Successive Shortest Path (SSP) using empirically
       inferred weekday/weekend slot capacities from `history["past_plan_slots"]`.
    4. Joint exposure-surface preventive upgrading with strict Spec §1 Rule 3-4
       enforcement and stale-`overdue` / stale-`exploited` guards.
"""
from __future__ import annotations

from functools import lru_cache
import heapq
import math
import statistics
from typing import Any

EXPLOITED_MULT = 10
OVERDUE_MULT = 5
SLA_BANDS = ((90, 7), (70, 30), (40, 90), (0, 180))

# Production hyperparameters selected via 5-profile multi-seed empirical ablations
DEFAULT_HORIZON = 14
DEFAULT_ALPHA = 0.95
COST_SCALE = 100


@lru_cache(maxsize=65536)
def parse_version(text: str) -> tuple[int, int, int]:
    """Parse MAJOR.MINOR.PATCH into a comparable numeric 3-tuple (Spec §3)."""
    parts = text.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _parse_ranges(
    ranges: list[dict[str, str | None]],
) -> list[tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]]:
    return [
        (
            parse_version(r["introduced"]) if r["introduced"] is not None else None,
            parse_version(r["fixed"]) if r["fixed"] is not None else None,
        )
        for r in ranges
    ]


def version_in_parsed_ranges(
    v_tuple: tuple[int, int, int],
    parsed_ranges: list[tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]],
) -> bool:
    """Return True iff v_tuple lies inside any [introduced, fixed) range."""
    for intro, fixed in parsed_ranges:
        if (intro is None or v_tuple >= intro) and (fixed is None or v_tuple < fixed):
            return True
    return False


def fix_by_for(opened_day: int, severity: int) -> int:
    """Compute Spec §9 SLA fix_by day for a newly opened exposure."""
    for floor, days in SLA_BANDS:
        if severity >= floor:
            return opened_day + days
    return opened_day + 180


def exposure_weight(
    criticality: int,
    severity: int,
    exploited_day: int | None,
    day: int,
    fix_by: int,
) -> int:
    """Spec §11 exact exposure weight on `day` (never trusts lagged overdue/exploited bools)."""
    exploited = exploited_day is not None and exploited_day <= day
    overdue = day > fix_by
    return (
        criticality
        * severity
        * (EXPLOITED_MULT if exploited else 1)
        * (OVERDUE_MULT if overdue else 1)
    )


def _sorted_releases(
    releases: dict[str, list[str]],
) -> dict[str, list[tuple[tuple[int, int, int], str]]]:
    """Return pkg -> sorted oldest-to-newest list of (version_tuple, version_str)."""
    out: dict[str, list[tuple[tuple[int, int, int], str]]] = {}
    for pkg, vers in releases.items():
        parsed = [(parse_version(v), v) for v in vers]
        if len(parsed) > 1 and any(parsed[i][0] > parsed[i + 1][0] for i in range(len(parsed) - 1)):
            parsed.sort(key=lambda x: x[0])
        out[pkg] = parsed
    return out


# ---------------------------------------------------------------------------
# Spec §14 Control Reference Policy
# ---------------------------------------------------------------------------


def baseline_starting_policy(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[str, list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Spec §14 starting policy (exact deterministic Control baseline)."""
    del history
    if slots <= 0 or not open_exposures:
        return []

    dow = day % 7
    sorted_rels = _sorted_releases(releases)
    parsed_adv_ranges: dict[
        str, list[tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]]
    ] = {}

    candidates: list[tuple[int, str, str, str, str]] = []
    for exp in open_exposures:
        dep_id = exp["deployment_id"]
        dep = deployments.get(dep_id)
        if dep is None or dow not in dep["windows"]:
            continue
        pkg = exp["package"]
        running = dep["packages"].get(pkg)
        if running is None:
            continue
        rels = sorted_rels.get(pkg)
        if not rels:
            continue
        adv_id = exp["advisory_id"]
        adv = advisories.get(adv_id)
        if adv is None:
            continue
        pr = parsed_adv_ranges.get(adv_id)
        if pr is None:
            pr = _parse_ranges(adv["ranges"])
            parsed_adv_ranges[adv_id] = pr

        run_v = parse_version(running)
        oldest_closer: str | None = None
        for v_tuple, v_str in rels:
            if v_tuple > run_v and not version_in_parsed_ranges(v_tuple, pr):
                oldest_closer = v_str
                break
        if oldest_closer is None:
            continue

        w = exposure_weight(
            dep["criticality"],
            adv["severity"],
            adv.get("exploited_day"),
            day,
            exp["fix_by"],
        )
        candidates.append((-w, dep_id, adv_id, pkg, oldest_closer))

    candidates.sort()
    upgrades: list[dict[str, str]] = []
    chosen: set[tuple[str, str]] = set()
    for _neg_w, dep_id, _adv_id, pkg, target_v in candidates:
        if len(upgrades) >= slots:
            break
        pair = (dep_id, pkg)
        if pair in chosen:
            continue
        chosen.add(pair)
        upgrades.append({"deployment_id": dep_id, "package": pkg, "version": target_v})
    return upgrades


# ---------------------------------------------------------------------------
# Production Solver Internals
# ---------------------------------------------------------------------------


def _next_window_dt(day: int, wset: set[int]) -> int:
    for dt in range(1, 8):
        if (day + dt) % 7 in wset:
            return dt
    return 7


def _expected_wait_days(wset: set[int]) -> float:
    total = 0
    for r in range(7):
        for dt in range(7):
            if (r + dt) % 7 in wset:
                total += dt
                break
    return total / 7.0


def _estimate_tau(
    advisories: dict[str, dict[str, Any]],
    prior_tau: float = 10.0,
    prior_k: float = 5.0,
) -> float:
    """Empirical-Bayes estimate of mean days from publication to exploitation."""
    obs_sum = 0.0
    obs_n = 0
    for adv in advisories.values():
        ed = adv.get("exploited_day")
        if ed is not None:
            dt = ed - adv["published_day"]
            if dt > 0:
                obs_sum += dt
                obs_n += 1
    return (prior_k * prior_tau + obs_sum) / (prior_k + obs_n)


def _estimate_future_slots(
    day: int,
    slots: int,
    history: dict[str, Any] | None,
    horizon: int,
    alpha: float,
) -> list[int]:
    """Infer future daily slot capacities by day-of-week from history['past_plan_slots']."""
    by_dow: dict[int, list[int]] = {}
    weekday_vals: list[int] = []
    weekend_vals: list[int] = []
    past = (history or {}).get("past_plan_slots") or []
    for p_day, p_slots in past:
        d = p_day % 7
        by_dow.setdefault(d, []).append(p_slots)
        if d < 5:
            weekday_vals.append(p_slots)
        else:
            weekend_vals.append(p_slots)

    today_dow = day % 7
    by_dow.setdefault(today_dow, []).append(slots)
    if today_dow < 5:
        weekday_vals.append(slots)
    else:
        weekend_vals.append(slots)

    med_weekday = int(statistics.median(weekday_vals)) if weekday_vals else slots
    med_weekend = int(statistics.median(weekend_vals)) if weekend_vals else max(1, med_weekday // 3)

    caps = [slots]
    for dt in range(1, horizon):
        d = (day + dt) % 7
        if d in by_dow:
            raw = int(statistics.median(by_dow[d]))
        elif d < 5:
            raw = med_weekday
        else:
            raw = med_weekend
        eff = max(0, int(round(raw * alpha)))
        if raw > 0 and alpha > 0.0 and eff == 0:
            eff = 1
        caps.append(eff)
    return caps


def _solve_exact_assignment(
    job_opts: list[tuple[int, list[tuple[int, int]]]],
    caps: list[int],
    horizon: int,
) -> list[int]:
    """Exact minimum-cost assignment via Reverse-Pull Johnson-Potential SSP.

    `job_opts[j]` = (overflow_cost, [(t, cost_t), ...]) with exact integer costs.
    Starts all jobs at overflow node `horizon` and pulls at most `sum(caps)`
    highest-saving augmenting paths into day nodes `0..horizon-1`.
    """
    n_jobs = len(job_opts)
    total_cap = sum(caps)
    if n_jobs == 0 or total_cap == 0:
        return [horizon] * n_jobs

    n_nodes = horizon + 1
    cap = list(caps) + [n_jobs + 10]
    count = [0] * n_nodes
    count[horizon] = n_jobs
    assign = [horizon] * n_jobs

    heaps: list[list[list[tuple[int, int]]]] = [
        [[] for _ in range(n_nodes)] for _ in range(n_nodes)
    ]
    adj_set: list[set[int]] = [set() for _ in range(n_nodes)]
    adj_list: list[list[int]] = [[] for _ in range(n_nodes)]
    h_heaps = heaps[horizon]
    max_saving = [0] * horizon

    for j, (ch, opts) in enumerate(job_opts):
        for t, ct in opts:
            diff = ct - ch
            h_heaps[t].append((diff, j))
            sav = -diff
            if sav > max_saving[t]:
                max_saving[t] = sav

    heapify = heapq.heapify
    heappop = heapq.heappop
    heappush = heapq.heappush

    for t in range(horizon):
        if h_heaps[t]:
            heapify(h_heaps[t])
            adj_set[horizon].add(t)
            adj_list[horizon].append(t)

    # Initial Johnson potentials: pi[horizon]=0, pi[t]=-max_saving[t] => all reduced costs >= 0
    pi = [-s for s in max_saving] + [0]
    INF = 10**18

    # Track nodes that currently hold >= 1 assigned job (only they can relax outgoing edges!)
    nonempty_nodes = [horizon]
    in_nonempty = [False] * n_nodes
    in_nonempty[horizon] = True

    for _ in range(min(total_cap, n_jobs)):
        if count[horizon] == 0:
            break
        dist = [INF] * n_nodes
        prev_node = [-1] * n_nodes
        prev_job = [-1] * n_nodes
        visited = [False] * n_nodes
        dist[horizon] = 0

        # Only need to expand nodes in `nonempty_nodes`!
        for _step in range(len(nonempty_nodes)):
            u = -1
            best_d = INF
            for node in nonempty_nodes:
                if not visited[node]:
                    dn = dist[node]
                    if dn < best_d:
                        best_d = dn
                        u = node
            if u == -1:
                break
            visited[u] = True
            row_heaps = heaps[u]
            pi_u = pi[u]
            for v in adj_list[u]:
                if visited[v]:
                    continue
                hv = row_heaps[v]
                while hv and assign[hv[0][1]] != u:
                    heappop(hv)
                if not hv:
                    continue
                raw_w, j_cand = hv[0]
                nd = best_d + raw_w + pi_u - pi[v]
                if nd < dist[v]:
                    dist[v] = nd
                    prev_node[v] = u
                    prev_job[v] = j_cand

        target = -1
        best_true = 0
        pi_h = pi[horizon]
        for v in range(horizon):
            if count[v] < cap[v]:
                dv = dist[v]
                if dv < INF:
                    true_c = dv + pi[v] - pi_h
                    if true_c < best_true:
                        best_true = true_c
                        target = v

        if target == -1:
            break

        for w in range(n_nodes):
            dw = dist[w]
            if dw < INF:
                pi[w] += dw

        cur = target
        path_edges: list[tuple[int, int, int]] = []
        while cur != horizon:
            p = prev_node[cur]
            path_edges.append((p, cur, prev_job[cur]))
            cur = p

        count[horizon] -= 1
        count[target] += 1
        if not in_nonempty[target]:
            in_nonempty[target] = True
            nonempty_nodes.append(target)
        for _u, v, j_move in path_edges:
            assign[j_move] = v
            ch, opts = job_opts[j_move]
            cv = ch
            if v != horizon:
                for t, ct in opts:
                    if t == v:
                        cv = ct
                        break
            v_heaps = heaps[v]
            v_aset = adj_set[v]
            v_alist = adj_list[v]
            if v != horizon:
                heappush(v_heaps[horizon], (ch - cv, j_move))
                if horizon not in v_aset:
                    v_aset.add(horizon)
                    v_alist.append(horizon)
            for z, cz in opts:
                if z != v:
                    heappush(v_heaps[z], (cz - cv, j_move))
                    if z not in v_aset:
                        v_aset.add(z)
                        v_alist.append(z)

    return assign


def build_plan(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[str, list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Compute an optimal, Rule 3/4 compliant daily patch plan."""
    if slots <= 0:
        return []

    horizon = DEFAULT_HORIZON
    alpha = DEFAULT_ALPHA
    dow = day % 7

    sorted_rels = _sorted_releases(releases)
    tau = _estimate_tau(advisories)
    inv_tau = 1.0 / tau
    decay = [0.0 if dt == 0 else (1.0 - math.exp(-dt * inv_tau)) for dt in range(horizon)]
    caps = _estimate_future_slots(day, slots, history, horizon, alpha)

    # Index advisories by package with parsed ranges
    pkg_advs: dict[str, list[tuple[str, dict[str, Any], list[Any]]]] = {}
    for aid, adv in advisories.items():
        pkg_advs.setdefault(adv["package"], []).append((aid, adv, _parse_ranges(adv["ranges"])))

    # Lazy integer-scaled per-advisory prefix sums:
    # adv_prefix_int[aid] = (P[0..horizon], s_last) where P[t] = sum_{u=0}^{t-1} s[u]
    adv_prefix_cache: dict[str, tuple[list[int], int]] = {}

    def get_adv_prefix(aid: str) -> tuple[list[int], int]:
        cached = adv_prefix_cache.get(aid)
        if cached is not None:
            return cached
        adv = advisories[aid]
        sev = adv["severity"]
        ed = adv.get("exploited_day")
        if ed is not None and ed <= day:
            val = sev * 10 * COST_SCALE
            p_arr = [val * t for t in range(horizon + 1)]
            res = (p_arr, val)
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                val = sev * COST_SCALE
                p_arr = [val * t for t in range(horizon + 1)]
                res = (p_arr, val)
            else:
                age = max(0, day - adv["published_day"])
                s_a = math.exp(-age * inv_tau)
                p_cond = (p * s_a) / ((1.0 - p) + p * s_a)
                nine_p = 9.0 * p_cond
                base = sev * COST_SCALE
                p_arr = [0] * (horizon + 1)
                acc = 0
                last_v = base
                for dt in range(horizon):
                    last_v = int(round(base * (1.0 + nine_p * decay[dt])))
                    acc += last_v
                    p_arr[dt + 1] = acc
                res = (p_arr, last_v)
        adv_prefix_cache[aid] = res
        return res

    def cum_with_overdue(p_arr: list[int], split: int, t: int) -> int:
        """Exact O(1) cumulative unit loss over [0, t) with 5x overdue starting at offset `split`."""
        if t <= split:
            return p_arr[t]
        if split <= 0:
            return 5 * p_arr[t]
        return 5 * p_arr[t] - 4 * p_arr[split]

    # Lazy cache:
    # 1) pkg_last_hits[pkg] = (last_vt, last_vs, hitting_adv_ids) — O(1) fast check on newest release only!
    # 2) pkg_vhits_cache[pkg] = full list for all versions (only computed when newest release IS vulnerable!)
    pkg_last_hits_cache: dict[str, tuple[tuple[int, int, int], str, tuple[str, ...]] | None] = {}
    pkg_vhits_cache: dict[str, list[tuple[tuple[int, int, int], str, tuple[str, ...]]]] = {}

    def _hits_for_v(vt: tuple[int, int, int], padvs: list[tuple[str, dict[str, Any], list[Any]]]) -> tuple[str, ...]:
        if not padvs:
            return ()
        out: list[str] = []
        for aid, _a, pr in padvs:
            for intro, fixed in pr:
                if (intro is None or vt >= intro) and (fixed is None or vt < fixed):
                    out.append(aid)
                    break
        return tuple(out)

    def get_pkg_last_hit(pkg: str) -> tuple[tuple[int, int, int], str, tuple[str, ...]] | None:
        if pkg in pkg_last_hits_cache:
            return pkg_last_hits_cache[pkg]
        rels = sorted_rels.get(pkg)
        if not rels:
            pkg_last_hits_cache[pkg] = None
            return None
        last_vt, last_vs = rels[-1]
        res = (last_vt, last_vs, _hits_for_v(last_vt, pkg_advs.get(pkg, [])))
        pkg_last_hits_cache[pkg] = res
        return res

    def get_pkg_vhits(pkg: str) -> list[tuple[tuple[int, int, int], str, tuple[str, ...]]]:
        cached = pkg_vhits_cache.get(pkg)
        if cached is not None:
            return cached
        rels = sorted_rels.get(pkg, [])
        padvs = pkg_advs.get(pkg, [])
        if not padvs:
            res = [(vt, vs, ()) for vt, vs in rels]
        else:
            res = [(vt, vs, _hits_for_v(vt, padvs)) for vt, vs in rels]
        pkg_vhits_cache[pkg] = res
        return res

    # Group open exposures by (deployment_id, package)
    open_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in open_exposures:
        open_by_pair.setdefault((e["deployment_id"], e["package"]), []).append(e)

    # Cache window metadata per window tuple
    win_meta_cache: dict[tuple[int, ...], tuple[list[int], float, int, float]] = {}

    def get_win_meta(windows: list[int]) -> tuple[list[int], float, int, float]:
        wkey = tuple(windows)
        cached = win_meta_cache.get(wkey)
        if cached is not None:
            return cached
        wset = set(windows)
        feas = [dt for dt in range(horizon) if (day + dt) % 7 in wset]
        avg_gap = max(1.0, 7.0 / max(1, len(wset)))
        next_dt = _next_window_dt(day, wset)
        ewait = _expected_wait_days(wset)
        val = (feas, avg_gap, next_dt, ewait)
        win_meta_cache[wkey] = val
        return val

    # 1. Build reactive jobs for the entire fleet
    job_meta: list[tuple[str, str, str]] = []
    job_opts: list[tuple[int, list[tuple[int, int]]]] = []
    # Also remember non-positive-gain closers for Rule 4 fallback
    closable_in_window_fallback: list[tuple[int, str, str, str]] = []

    for (dep_id, pkg), exps in sorted(open_by_pair.items()):
        dep = deployments.get(dep_id)
        if dep is None:
            continue
        running = dep["packages"].get(pkg)
        if running is None:
            continue
        last_info = get_pkg_last_hit(pkg)
        if last_info is None:
            continue
        run_v = parse_version(running)
        last_vt, last_vs, last_hits = last_info
        if last_vt <= run_v:
            continue

        feas, avg_gap, next_dt, _ewait = get_win_meta(dep["windows"])
        if not feas:
            continue
        crit = dep["criticality"]

        # Fast path: newest version has ZERO active advisories -> closes ALL open exposures!
        if not last_hits:
            exp_terms = [
                (get_adv_prefix(e["advisory_id"]), e["fix_by"] - day + 1)
                for e in exps
            ]
            # Total loss over [0, horizon)
            acc = 0
            last_daily = 0
            for (p_arr, s_last), split in exp_terms:
                acc += cum_with_overdue(p_arr, split, horizon)
                last_daily += s_last * 5 if horizon > split else s_last
            acc *= crit
            if acc > 0:
                last_daily *= crit
                tail = int(round(max(0, last_daily) * avg_gap))
                overflow_c = acc + tail
                opts: list[tuple[int, int]] = []
                for t in feas:
                    if t == 0:
                        opts.append((0, 0))
                    else:
                        ct = 0
                        for (p_arr, _sl), split in exp_terms:
                            ct += cum_with_overdue(p_arr, split, t)
                        opts.append((t, ct * crit))
                job_meta.append((dep_id, pkg, last_vs))
                job_opts.append((overflow_c, opts))
            elif feas[0] == 0:
                closable_in_window_fallback.append((0, dep_id, pkg, last_vs))
            continue

        # General path: evaluate all candidate target versions > running using O(1) prefix sums
        vhits = get_pkg_vhits(pkg)
        open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
        cur_loss = 0
        for aid, fb in open_fb.items():
            p_arr, _sl = get_adv_prefix(aid)
            cur_loss += cum_with_overdue(p_arr, fb - day + 1, horizon)

        best_v: str | None = None
        best_key: tuple[int, int, int] | None = None
        best_res_loss = cur_loss
        best_hits: tuple[str, ...] = ()

        for idx, (vt, vs, hits) in enumerate(vhits):
            if vt <= run_v:
                continue
            hit_set = set(hits)
            if not any(aid not in hit_set for aid in open_fb):
                continue
            res_l = 0
            for aid in hits:
                fb = open_fb.get(aid)
                if fb is None:
                    fb = fix_by_for(day, advisories[aid]["severity"])
                p_arr, _sl = get_adv_prefix(aid)
                res_l += cum_with_overdue(p_arr, fb - day + 1, horizon)
            key = (-res_l, -len(hits), idx)
            if best_key is None or key > best_key:
                best_key = key
                best_v = vs
                best_res_loss = res_l
                best_hits = hits

        if best_v is None:
            continue

        gain = crit * (cur_loss - best_res_loss)
        if gain > 0:
            hit_set = set(best_hits)
            delta_terms: list[tuple[tuple[list[int], int], int, int]] = []
            for aid, fb in open_fb.items():
                if aid not in hit_set:
                    delta_terms.append((get_adv_prefix(aid), fb - day + 1, 1))
            for aid in best_hits:
                if aid not in open_fb:
                    fb_new = fix_by_for(day, advisories[aid]["severity"])
                    delta_terms.append((get_adv_prefix(aid), fb_new - day + 1, -1))
            last_daily = 0
            for (_p_arr, s_last), split, sign in delta_terms:
                last_daily += sign * (s_last * 5 if horizon > split else s_last)
            last_daily *= crit
            tail = int(round(max(0, last_daily) * avg_gap))
            overflow_c = gain + tail
            opts = []
            for t in feas:
                if t == 0:
                    opts.append((0, 0))
                else:
                    ct = 0
                    for (p_arr, _sl), split, sign in delta_terms:
                        ct += sign * cum_with_overdue(p_arr, split, t)
                    opts.append((t, ct * crit))
            job_meta.append((dep_id, pkg, best_v))
            job_opts.append((overflow_c, opts))
        elif feas[0] == 0:
            closable_in_window_fallback.append((-gain, dep_id, pkg, best_v))

    # 2. Compute safe exposure-surface preventive candidates for today's in-window deployments
    in_window_deps = [dep for dep in deployments.values() if dow in dep["windows"]]
    prev_cands: list[tuple[float, str, str, str, int, float]] = []

    if in_window_deps:
        # Fleet prevalence for empirical-Bayes package advisory rate
        pkg_installs: dict[str, int] = {}
        total_installs = 0
        for dep in deployments.values():
            for pkg in dep["packages"]:
                pkg_installs[pkg] = pkg_installs.get(pkg, 0) + 1
                total_installs += 1

        # Identify packages with currently unreleased announced fixes (avoid upgrading twice)
        pending_fix_pkgs: set[str] = set()
        for pkg, padvs in pkg_advs.items():
            rels = sorted_rels.get(pkg)
            max_rel = rels[-1][0] if rels else None
            for _aid, _adv, pr in padvs:
                for _intro, fixed in pr:
                    if fixed is not None and (max_rel is None or fixed > max_rel):
                        pending_fix_pkgs.add(pkg)
                        break

        # Collect packages present on today's in-window deployments
        in_win_pkgs: set[str] = set()
        for dep in in_window_deps:
            in_win_pkgs.update(dep["packages"].keys())

        pkg_safe_latest: dict[str, tuple[int, tuple[int, int, int], str, int]] = {}
        pkg_ver_idx: dict[str, dict[str, int]] = {}
        for pkg in in_win_pkgs:
            if pkg in pending_fix_pkgs:
                continue
            rels = sorted_rels.get(pkg)
            if not rels or len(rels) < 2:
                continue
            L = len(rels)
            last_info = get_pkg_last_hit(pkg)
            if last_info is not None and not last_info[2]:
                pkg_safe_latest[pkg] = (L - 1, last_info[0], last_info[1], L)
                pkg_ver_idx[pkg] = {v_s: i for i, (_vt, v_s) in enumerate(rels)}
                continue
            vhits = get_pkg_vhits(pkg)
            for idx in range(L - 1, 0, -1):
                vt, vs, hits = vhits[idx]
                if not hits:
                    pkg_safe_latest[pkg] = (idx, vt, vs, L)
                    pkg_ver_idx[pkg] = {v_s: i for i, (_vt, v_s, _h) in enumerate(vhits)}
                    break

        if pkg_safe_latest:
            total_advs = len(advisories)
            fleet_adv_rate = max(1.0, total_advs / max(1.0, float(day + 1))) if total_advs > 0 else 4.0
            n_pkgs = max(1, len(sorted_rels))
            prior_strength = 8.0
            pkg_rate: dict[str, float] = {}
            for pkg in pkg_safe_latest:
                obs_adv = len(pkg_advs.get(pkg, ()))
                prior_share = (
                    pkg_installs[pkg] / total_installs
                    if (total_installs > 0 and pkg in pkg_installs)
                    else (1.0 / n_pkgs)
                )
                share = (obs_adv + prior_strength * prior_share) / (total_advs + prior_strength)
                pkg_rate[pkg] = fleet_adv_rate * share

            if advisories:
                avg_sev = (sum(a["severity"] for a in advisories.values()) + 650.0) / (
                    len(advisories) + 10.0
                )
            else:
                avg_sev = 65.0

            # Precompute interval exposure probabilities per (L, k)
            # Only depends on (L, run_idx, safe_idx) -> cache per package & run_idx
            p1_cache: dict[tuple[int, int], float] = {}

            def get_p1(L: int, k: int) -> float:
                if L < 3:
                    return 0.5 if k < L - 1 else 0.0
                if k >= L - 1:
                    return 0.0
                key = (L, k)
                v = p1_cache.get(key)
                if v is not None:
                    return v
                denom = L - 2
                s_val = sum((L - 1 - k) / (L - 1 - i) for i in range(min(k + 1, denom))) / denom
                p1_cache[key] = s_val
                return s_val

            for dep in in_window_deps:
                dep_id = dep["deployment_id"]
                crit = dep["criticality"]
                _feas, _avg_gap, gap, ewait = get_win_meta(dep["windows"])
                imm_c1 = 0.5 * gap * (gap - 1)
                ongoing_c1 = 10.0 * ewait
                c2_pen = 10.0 * (2.0 + ewait)
                base_factor = crit * avg_sev * 1.45

                for pkg, running in dep["packages"].items():
                    if (dep_id, pkg) in open_by_pair:
                        continue
                    safe_info = pkg_safe_latest.get(pkg)
                    if safe_info is None:
                        continue
                    safe_idx, safe_vt, safe_vs, L = safe_info
                    if safe_vt <= parse_version(running):
                        continue
                    run_idx = pkg_ver_idx[pkg].get(running, 0)
                    p1_run = get_p1(L, run_idx)
                    p1_safe = get_p1(L, safe_idx)
                    delta_p1 = p1_run - p1_safe
                    if delta_p1 <= 0.0:
                        continue
                    if L >= 3:
                        denom = L - 2
                        delta_p2 = (min(safe_idx + 1, denom) - min(run_idx + 1, denom)) / denom
                    else:
                        delta_p2 = 0.0
                    net_days = 0.70 * delta_p1 * (imm_c1 + ongoing_c1) - 0.30 * delta_p2 * c2_pen
                    if net_days <= 0.0:
                        continue
                    val = base_factor * pkg_rate[pkg] * net_days
                    if val > 0.0:
                        prev_cands.append((val, dep_id, pkg, safe_vs, gap, ewait))

            prev_cands.sort(key=lambda x: (-x[0], x[1], x[2]))

            # Insert top today-window preventive jobs into the exact assignment solver (joint H3b)
            for val, dep_id, pkg, safe_vs, gap, ewait in prev_cands[: slots + 10]:
                v_scaled = int(round(val * COST_SCALE))
                if v_scaled <= 0:
                    continue
                opts_p: list[tuple[int, int]] = [(0, -v_scaled)]
                if gap < horizon:
                    imm_share = (0.5 * gap * (gap - 1)) / max(1e-6, 0.5 * gap * (gap - 1) + 10.0 * ewait)
                    rem_val = int(round(v_scaled * max(0.0, 1.0 - imm_share) * 0.85))
                    opts_p.append((gap, -rem_val))
                job_meta.append((dep_id, pkg, safe_vs))
                job_opts.append((0, opts_p))

    # 3. Solve exact multi-day assignment
    assign = _solve_exact_assignment(job_opts, caps, horizon)

    upgrades: list[dict[str, str]] = []
    chosen: set[tuple[str, str]] = set()
    for j, t in enumerate(assign):
        if t == 0:
            dep_id, pkg, target_v = job_meta[j]
            pair = (dep_id, pkg)
            if pair not in chosen and len(upgrades) < slots:
                chosen.add(pair)
                upgrades.append({"deployment_id": dep_id, "package": pkg, "version": target_v})

    # 4. Strict Spec §1 Rule 4 guarantee: never leave slots unused while any in-window exposure is closable
    if len(upgrades) < slots:
        # First check any reactive jobs assigned to future days/overflow that ARE eligible today
        r4_extra: list[tuple[int, str, str, str]] = list(closable_in_window_fallback)
        for j, t in enumerate(assign):
            if t != 0:
                dep_id, pkg, target_v = job_meta[j]
                if (dep_id, pkg) in open_by_pair and (dep_id, pkg) not in chosen:
                    dep = deployments[dep_id]
                    if dow in dep["windows"]:
                        ch, opts = job_opts[j]
                        c0 = ch
                        for ot, oct_val in opts:
                            if ot == 0:
                                c0 = oct_val
                                break
                        r4_extra.append((-(ch - c0), dep_id, pkg, target_v))
        r4_extra.sort()
        for _neg, dep_id, pkg, target_v in r4_extra:
            if len(upgrades) >= slots:
                break
            pair = (dep_id, pkg)
            if pair not in chosen:
                chosen.add(pair)
                upgrades.append({"deployment_id": dep_id, "package": pkg, "version": target_v})

    # 5. Surplus preventive fill (if slots still remain after closing all closable exposures)
    if len(upgrades) < slots and prev_cands:
        for _val, dep_id, pkg, safe_vs, _gap, _ewait in prev_cands:
            if len(upgrades) >= slots:
                break
            pair = (dep_id, pkg)
            if pair not in chosen:
                chosen.add(pair)
                upgrades.append({"deployment_id": dep_id, "package": pkg, "version": safe_vs})

    return upgrades
