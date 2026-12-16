"""Stage 2 Exposure patch planner (pure Python 3.12 stdlib, zero app.* imports).

Exports:
- `order(ecosystem, text)`: exact 4-ecosystem version comparator (`plain`, `wren`, `heron`, `crane`)
  matching `world_2.order` identically.
- `baseline_starting_policy(...)`: exact Stage 2 "A starting policy" Control reference.
- `build_plan(...)`: empirically winning Stage 2 optimization solver combining:
    1. Freeze-aware rolling-horizon feasibility (`windows` + inclusive `freezes`) and
       Empirical-Bayes age-conditioned exploitation survival hazard.
    2. Net-safe multi-advisory version selection across all 4 ecosystems (handling
       equivalent spellings, yanked releases, and multi-advisory traps).
    3. Joint Incremental Exact-SSP (`plain` jobs with exact clamped Johnson-potential
       O(H^2) live `shrink_cap` & exact reverse-Dijkstra multi-day slot shadow prices)
       coupled with monotone-submodular shared-bundle scheduling (`wren`/`heron`/`crane`)
       and cross-day shift / 1-swap primal local search.
    4. Safe 0-slot piggybacking onto selected non-`plain` bundles, strict Rule 3 & Rule 4
       enforcement, and spare-slot preventive bundle/singleton fill.
"""
from __future__ import annotations

import bisect
from functools import lru_cache
import heapq
import math
import re
import statistics
from typing import Any

ECOSYSTEMS = ("plain", "wren", "heron", "crane")
LONGEST = 64
EXPLOITED_MULT = 10
OVERDUE_MULT = 5
SLA_BANDS = ((90, 7), (70, 30), (40, 90), (0, 180))

DEFAULT_HORIZON = 14
DEFAULT_ALPHA = 0.95
COST_SCALE = 100

_N = r"(?:0|[1-9][0-9]{0,8})"
_PLAIN_RE = re.compile(rf"({_N})\.({_N})\.({_N})")
_WREN_RE = re.compile(
    rf"({_N})\.({_N})\.({_N})(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_WREN_NUM_RE = re.compile(_N)
_HERON_RE = re.compile(
    rf"(?:({_N})!)?({_N}(?:\.{_N}){{0,4}})(?:(a|b|rc)({_N})|\.(post|dev)({_N}))?"
)
_CRANE_RE = re.compile(rf"(?:({_N}):)?([0-9][0-9A-Za-z.+~]*)(?:-([0-9A-Za-z.+~]+))?")
_CRANE_TEN_DIGITS_RE = re.compile(r"[0-9]{10}")
_CRANE_RUNS_RE = re.compile(r"([^0-9]*)([0-9]*)")
_HERON_RANK = {"dev": 0, "a": 1, "b": 2, "rc": 3, None: 4, "post": 5}
_CRANE_END = ((0,), 0)
_CRANE_SPECIAL = {"~": -1, ".": 300, "+": 301}


# ---------------------------------------------------------------------------
# 4-Ecosystem Version Order (matches world_2.order identically)
# ---------------------------------------------------------------------------


def _parse_plain(text: str) -> tuple[int, int, int]:
    found = _PLAIN_RE.fullmatch(text)
    if not found:
        raise ValueError(f"not a plain version: {text!r}")
    return (int(found[1]), int(found[2]), int(found[3]))


def _parse_wren(text: str) -> tuple[Any, ...]:
    found = _WREN_RE.fullmatch(text)
    if not found:
        raise ValueError(f"not a wren version: {text!r}")
    core = (int(found[1]), int(found[2]), int(found[3]))
    pre = found[4]
    if pre is None:
        return (core, 1, ())
    ids: list[tuple[int, Any]] = []
    for ident in pre.split("."):
        if ident.isdigit():
            if not _WREN_NUM_RE.fullmatch(ident):
                raise ValueError(f"not a wren version: {text!r}")
            ids.append((1, int(ident)))
        else:
            ids.append((0, ident))
    return (core, 0, tuple(ids))


def _parse_heron(text: str) -> tuple[Any, ...]:
    found = _HERON_RE.fullmatch(text)
    if not found:
        raise ValueError(f"not a heron version: {text!r}")
    epoch, release, pre, pre_n, other, other_n = found.groups()
    numbers = [int(n) for n in release.split(".")]
    while numbers and numbers[-1] == 0:
        numbers.pop()
    kind, n = (pre, pre_n) if pre else (other, other_n)
    return (int(epoch or 0), tuple(numbers), _HERON_RANK[kind], int(n or 0))


def _crane_part(text: str) -> tuple[Any, ...]:
    runs = [
        (tuple(_CRANE_SPECIAL.get(ch, ord(ch)) for ch in letters) + (0,), int(digits or 0))
        for letters, digits in _CRANE_RUNS_RE.findall(text)
        if letters or digits
    ]
    return (*runs, _CRANE_END)


def _parse_crane(text: str) -> tuple[Any, ...]:
    found = _CRANE_RE.fullmatch(text)
    if not found or _CRANE_TEN_DIGITS_RE.search(text):
        raise ValueError(f"not a crane version: {text!r}")
    epoch, upstream, revision = found.groups()
    return (int(epoch or 0), _crane_part(upstream), _crane_part(revision or "0"))


_PARSERS = {
    "plain": _parse_plain,
    "wren": _parse_wren,
    "heron": _parse_heron,
    "crane": _parse_crane,
}


@lru_cache(maxsize=None)
def order(ecosystem: str, text: str) -> tuple[Any, ...]:
    """Return canonical comparable tuple for `text` in `ecosystem` (matches world_2.order)."""
    parser = _PARSERS.get(ecosystem)
    if parser is None or not isinstance(text, str) or not text.isascii() or len(text) > LONGEST:
        raise ValueError(f"not a {ecosystem} version: {text!r}")
    return parser(text)


def same_version(ecosystem: str, a: str, b: str) -> bool:
    """Return True iff `a` and `b` represent the same version in `ecosystem`."""
    return order(ecosystem, a) == order(ecosystem, b)


def _parse_ranges(
    ecosystem: str,
    ranges: list[dict[str, str | None]],
) -> list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]:
    return [
        (
            order(ecosystem, r["introduced"]) if r["introduced"] is not None else None,
            order(ecosystem, r["fixed"]) if r["fixed"] is not None else None,
        )
        for r in ranges
    ]


def version_in_parsed_ranges(
    v_ord: tuple[Any, ...],
    parsed_ranges: list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]],
) -> bool:
    """Return True iff v_ord lies inside any [introduced, fixed) range."""
    for intro, fixed in parsed_ranges:
        if (intro is None or v_ord >= intro) and (fixed is None or v_ord < fixed):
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
    """Spec §11 exact exposure weight on `day` (never trusts lagged booleans)."""
    exploited = exploited_day is not None and exploited_day <= day
    overdue = day > fix_by
    return (
        criticality
        * severity
        * (EXPLOITED_MULT if exploited else 1)
        * (OVERDUE_MULT if overdue else 1)
    )


def is_frozen(dep: dict[str, Any], day: int) -> bool:
    """Return True iff `dep` has an inclusive freeze covering `day`."""
    for start, until in dep.get("freezes", ()):
        if start <= day <= until:
            return True
    return False


def _sorted_releases(
    releases: dict[tuple[str, str], list[str]],
) -> dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]]:
    """Return (eco, pkg) -> sorted oldest-to-newest list of (order_tuple, version_str)."""
    out: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]] = {}
    for key, vers in releases.items():
        eco = key[0]
        parsed = [(order(eco, v), v) for v in vers]
        if len(parsed) > 1 and any(parsed[i][0] > parsed[i + 1][0] for i in range(len(parsed) - 1)):
            parsed.sort(key=lambda x: x[0])
        out[key] = parsed
    return out


# ---------------------------------------------------------------------------
# Stage 2 Control Reference Policy (Spec "A starting policy")
# ---------------------------------------------------------------------------


def baseline_starting_policy(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Exact Stage 2 'A starting policy' (Control baseline)."""
    del history
    if slots <= 0 or not open_exposures:
        return []

    dow = day % 7
    sorted_rels = _sorted_releases(releases)
    parsed_adv_ranges: dict[
        str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]
    ] = {}

    eligible_deps: dict[str, dict[str, Any]] = {}
    for dep_id, dep in deployments.items():
        if dow in dep["windows"] and not is_frozen(dep, day):
            eligible_deps[dep_id] = dep

    ranked: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []
    for exp in open_exposures:
        dep_id = exp["deployment_id"]
        dep = eligible_deps.get(dep_id)
        if dep is None:
            continue
        eco = exp["ecosystem"]
        pkg = exp["package"]
        key = (eco, pkg)
        running = dep["packages"].get(key)
        if running is None or not sorted_rels.get(key):
            continue
        adv_id = exp["advisory_id"]
        adv = advisories.get(adv_id)
        if adv is None:
            continue
        w = exposure_weight(
            dep["criticality"],
            adv["severity"],
            adv.get("exploited_day"),
            day,
            exp["fix_by"],
        )
        ranked.append((-w, dep_id, adv_id, eco, pkg, order(eco, running)))

    ranked.sort()

    upgrades: list[dict[str, str]] = []
    chosen_pairs: set[tuple[str, str, str]] = set()
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
    used_slots = 0

    for _neg_w, dep_id, adv_id, eco, pkg, run_ord in ranked:
        pair = (dep_id, eco, pkg)
        if pair in chosen_pairs:
            continue
        key = (eco, pkg)
        rels = sorted_rels[key]
        pr = parsed_adv_ranges.get(adv_id)
        if pr is None:
            pr = _parse_ranges(eco, advisories[adv_id]["ranges"])
            parsed_adv_ranges[adv_id] = pr

        target_str: str | None = None
        target_ord: tuple[Any, ...] | None = None
        extra_cost = 0
        for v_ord, v_str in rels:
            if v_ord <= run_ord:
                continue
            if version_in_parsed_ranges(v_ord, pr):
                continue
            need = 1 if eco == "plain" else (0 if (eco, pkg, v_ord) in opened_bundles else 1)
            if used_slots + need <= slots:
                target_str = v_str
                target_ord = v_ord
                extra_cost = need
                break

        if target_str is None:
            continue

        chosen_pairs.add(pair)
        used_slots += extra_cost
        if eco != "plain" and target_ord is not None:
            opened_bundles.add((eco, pkg, target_ord))
        upgrades.append(
            {
                "deployment_id": dep_id,
                "ecosystem": eco,
                "package": pkg,
                "version": target_str,
            }
        )

    return upgrades


# ---------------------------------------------------------------------------
# Incremental Exact Reverse-Pull Johnson-Potential SSP Engine
# ---------------------------------------------------------------------------


class _IncrementalSSP:
    """Exact (H+1)-node min-cost assignment with O(H^2) live `shrink_cap(t)` & `exact_slot_prices()`."""

    def __init__(
        self,
        job_opts: list[tuple[int, list[tuple[int, int]]]],
        caps: list[int],
        horizon: int,
    ) -> None:
        self.job_opts = job_opts
        self.horizon = horizon
        self.n_nodes = horizon + 1
        n_jobs = len(job_opts)
        self.cap = list(caps) + [n_jobs + 10]
        self.count = [0] * self.n_nodes
        self.count[horizon] = n_jobs
        self.assign = [horizon] * n_jobs
        self.heaps: list[list[list[tuple[int, int]]]] = [
            [[] for _ in range(self.n_nodes)] for _ in range(self.n_nodes)
        ]
        self.adj_set: list[set[int]] = [set() for _ in range(self.n_nodes)]
        self.adj_list: list[list[int]] = [[] for _ in range(self.n_nodes)]
        self.pi = [0] * self.n_nodes
        self.nonempty_nodes = [horizon]
        self.in_nonempty = [False] * self.n_nodes
        self.in_nonempty[horizon] = True
        self.INF = 10**18

        if n_jobs == 0 or sum(caps) == 0:
            return

        h_heaps = self.heaps[horizon]
        max_sav = [0] * horizon
        for j, (ch, opts) in enumerate(job_opts):
            for t, ct in opts:
                diff = ct - ch
                h_heaps[t].append((diff, j))
                if -diff > max_sav[t]:
                    max_sav[t] = -diff

        heapify = heapq.heapify
        for t in range(horizon):
            if h_heaps[t]:
                heapify(h_heaps[t])
                self.adj_set[horizon].add(t)
                self.adj_list[horizon].append(t)

        self.pi = [-s for s in max_sav] + [0]
        self._initial_fill(min(sum(caps), n_jobs))

    def _move_job_to(self, j_move: int, v: int) -> None:
        self.assign[j_move] = v
        ch, opts = self.job_opts[j_move]
        cv = ch
        h = self.horizon
        if v != h:
            for t, ct in opts:
                if t == v:
                    cv = ct
                    break
        v_heaps = self.heaps[v]
        v_aset = self.adj_set[v]
        v_alist = self.adj_list[v]
        heappush = heapq.heappush
        if v != h:
            heappush(v_heaps[h], (ch - cv, j_move))
            if h not in v_aset:
                v_aset.add(h)
                v_alist.append(h)
        for z, cz in opts:
            if z != v:
                heappush(v_heaps[z], (cz - cv, j_move))
                if z not in v_aset:
                    v_aset.add(z)
                    v_alist.append(z)

    def _dijkstra_from(self, src: int) -> tuple[list[int], list[int], list[int]]:
        n = self.n_nodes
        INF = self.INF
        dist = [INF] * n
        prev_node = [-1] * n
        prev_job = [-1] * n
        visited = [False] * n
        dist[src] = 0
        assign = self.assign
        heaps = self.heaps
        pi = self.pi
        adj_list = self.adj_list
        nonempty = self.nonempty_nodes
        heappop = heapq.heappop

        for _ in range(len(nonempty)):
            u = -1
            best_d = INF
            for node in nonempty:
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
        return dist, prev_node, prev_job

    def _initial_fill(self, max_steps: int) -> None:
        h = self.horizon
        INF = self.INF
        for _ in range(max_steps):
            if self.count[h] == 0:
                break
            dist, prev_node, prev_job = self._dijkstra_from(h)
            target = -1
            best_true = 0
            pi_h = self.pi[h]
            for v in range(h):
                if self.count[v] < self.cap[v]:
                    dv = dist[v]
                    if dv < INF:
                        true_c = dv + self.pi[v] - pi_h
                        if true_c < best_true:
                            best_true = true_c
                            target = v
            if target == -1:
                break
            d_t = dist[target]
            for w in range(self.n_nodes):
                dw = dist[w]
                self.pi[w] += dw if dw < d_t else d_t
            cur = target
            path: list[tuple[int, int, int]] = []
            while cur != h:
                p = prev_node[cur]
                path.append((p, cur, prev_job[cur]))
                cur = p
            self.count[h] -= 1
            self.count[target] += 1
            if not self.in_nonempty[target]:
                self.in_nonempty[target] = True
                self.nonempty_nodes.append(target)
            for _u, v, j_move in path:
                self._move_job_to(j_move, v)

    def shrink_cap(self, day_t: int) -> int:
        """Reduce cap[day_t] by 1 and maintain exact global min-cost assignment in O(H^2)."""
        self.cap[day_t] -= 1
        if self.count[day_t] <= self.cap[day_t]:
            return 0
        dist, prev_node, prev_job = self._dijkstra_from(day_t)
        INF = self.INF
        target = -1
        best_true = INF
        pi_src = self.pi[day_t]
        for v in range(self.n_nodes):
            if v != day_t and self.count[v] < self.cap[v]:
                dv = dist[v]
                if dv < INF:
                    true_c = dv + self.pi[v] - pi_src
                    if true_c < best_true:
                        best_true = true_c
                        target = v
        if target == -1:
            return 0
        d_t = dist[target]
        for w in range(self.n_nodes):
            dw = dist[w]
            self.pi[w] += dw if dw < d_t else d_t
        cur = target
        path: list[tuple[int, int, int]] = []
        while cur != day_t:
            p = prev_node[cur]
            path.append((p, cur, prev_job[cur]))
            cur = p
        self.count[day_t] -= 1
        self.count[target] += 1
        if not self.in_nonempty[target]:
            self.in_nonempty[target] = True
            self.nonempty_nodes.append(target)
        for _u, v, j_move in path:
            self._move_job_to(j_move, v)
        return best_true

    def exact_slot_prices(self) -> list[int]:
        """Exact marginal displacement cost of taking 1 slot on EVERY day t=0..H-1 via 1 reverse Dijkstra."""
        n = self.n_nodes
        h = self.horizon
        INF = self.INF
        assign = self.assign
        heaps = self.heaps
        pi = self.pi
        heappop = heapq.heappop

        rev_edges: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for u in self.nonempty_nodes:
            if self.count[u] <= 0:
                continue
            row = heaps[u]
            pi_u = pi[u]
            for v in self.adj_list[u]:
                hv = row[v]
                while hv and assign[hv[0][1]] != u:
                    heappop(hv)
                if hv:
                    rc = hv[0][0] + pi_u - pi[v]
                    if rc < 0:
                        rc = 0
                    rev_edges[v].append((u, rc))

        min_pi_free = min(pi[v] for v in range(n) if self.count[v] < self.cap[v])
        rev_dist = [INF] * n
        visited = [False] * n
        for v in range(n):
            if self.count[v] < self.cap[v]:
                rev_dist[v] = pi[v] - min_pi_free

        for _ in range(n):
            v = -1
            bd = INF
            for node in range(n):
                if not visited[node]:
                    dn = rev_dist[node]
                    if dn < bd:
                        bd = dn
                        v = node
            if v == -1:
                break
            visited[v] = True
            for u, rc in rev_edges[v]:
                if not visited[u]:
                    nd = bd + rc
                    if nd < rev_dist[u]:
                        rev_dist[u] = nd

        prices = [0] * h
        for t in range(h):
            if self.count[t] >= self.cap[t] and self.cap[t] > 0 and rev_dist[t] < INF:
                prices[t] = max(0, rev_dist[t] + min_pi_free - pi[t])
        return prices


# ---------------------------------------------------------------------------
# Production Optimization Solver Helpers
# ---------------------------------------------------------------------------


def _estimate_tau(
    advisories: dict[str, dict[str, Any]],
    prior_tau: float = 10.0,
    prior_k: float = 5.0,
) -> float:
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


def build_plan(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Compute an empirically optimal, Rule 3 & Rule 4 compliant Stage 2 daily patch plan."""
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

    # Group advisories by (eco, pkg) WITHOUT parsing ranges yet (lazy parse only active packages!)
    raw_pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for aid, adv in advisories.items():
        raw_pkg_advs.setdefault((adv["ecosystem"], adv["package"]), []).append((aid, adv))

    parsed_pkg_advs_cache: dict[tuple[str, str], list[tuple[str, dict[str, Any], list[Any]]]] = {}

    def get_pkg_advs(key: tuple[str, str]) -> list[tuple[str, dict[str, Any], list[Any]]]:
        cached = parsed_pkg_advs_cache.get(key)
        if cached is not None:
            return cached
        raw = raw_pkg_advs.get(key)
        if not raw:
            parsed_pkg_advs_cache[key] = []
            return []
        eco = key[0]
        res = [(aid, adv, _parse_ranges(eco, adv["ranges"])) for aid, adv in raw]
        parsed_pkg_advs_cache[key] = res
        return res

    # Today-eligible deployments (in window AND not frozen on day), sorted for determinism
    eligible_today: dict[str, dict[str, Any]] = {}
    for dep_id in sorted(deployments):
        dep = deployments[dep_id]
        if dow in dep["windows"] and not is_frozen(dep, day):
            eligible_today[dep_id] = dep

    # Fast cached window & freeze-aware feasibility info
    win_no_freeze_cache: dict[tuple[int, ...], tuple[list[int], int, float, float]] = {}
    dep_feas_cache: dict[str, tuple[list[int], int, float, float]] = {}

    def _win_stats(windows: list[int]) -> tuple[list[int], int, float, float]:
        wkey = tuple(windows)
        cached = win_no_freeze_cache.get(wkey)
        if cached is not None:
            return cached
        wset = set(windows)
        feas = [dt for dt in range(horizon) if (day + dt) % 7 in wset]
        next_dt = 7
        for dt in range(1, 8):
            if (day + dt) % 7 in wset:
                next_dt = dt
                break
        avg_gap = max(1.0, 7.0 / max(1, len(wset)))
        total_w = 0
        for r in range(7):
            for dt in range(7):
                if (r + dt) % 7 in wset:
                    total_w += dt
                    break
        val = (feas, next_dt, avg_gap, total_w / 7.0)
        win_no_freeze_cache[wkey] = val
        return val

    def get_dep_feas(dep_id: str) -> tuple[list[int], int, float, float]:
        cached = dep_feas_cache.get(dep_id)
        if cached is not None:
            return cached
        dep = deployments[dep_id]
        freezes = dep.get("freezes", ())
        base_feas, base_next, avg_gap, ewait = _win_stats(dep["windows"])
        if not freezes:
            res = (base_feas, base_next, avg_gap, ewait)
        else:
            # Filter only freezes overlapping [day, day + 60]
            active_f = [(f, u) for f, u in freezes if u >= day and f <= day + 60]
            if not active_f:
                res = (base_feas, base_next, avg_gap, ewait)
            else:
                feas = [
                    dt for dt in base_feas if not any(f <= day + dt <= u for f, u in active_f)
                ]
                wset = set(dep["windows"])
                next_dt = 60
                for dt in range(1, 61):
                    d_abs = day + dt
                    if d_abs % 7 in wset and not any(f <= d_abs <= u for f, u in active_f):
                        next_dt = dt
                        break
                res = (feas, next_dt, avg_gap, ewait)
        dep_feas_cache[dep_id] = res
        return res

    # Lazy integer-scaled per-advisory prefix sums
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
            res = ([val * t for t in range(horizon + 1)], val)
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                val = sev * COST_SCALE
                res = ([val * t for t in range(horizon + 1)], val)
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

    pkg_last_hits_cache: dict[tuple[str, str], tuple[tuple[Any, ...], str, tuple[str, ...]] | None] = {}
    pkg_vhits_cache: dict[tuple[str, str], list[tuple[tuple[Any, ...], str, tuple[str, ...]]]] = {}

    def _hits_for_v(
        v_ord: tuple[Any, ...],
        padvs: list[tuple[str, dict[str, Any], list[Any]]],
    ) -> tuple[str, ...]:
        if not padvs:
            return ()
        out: list[str] = []
        for aid, _a, pr in padvs:
            for intro, fixed in pr:
                if (intro is None or v_ord >= intro) and (fixed is None or v_ord < fixed):
                    out.append(aid)
                    break
        return tuple(out)

    def get_pkg_last_hit(
        key: tuple[str, str],
    ) -> tuple[tuple[Any, ...], str, tuple[str, ...]] | None:
        if key in pkg_last_hits_cache:
            return pkg_last_hits_cache[key]
        rels = sorted_rels.get(key)
        if not rels:
            pkg_last_hits_cache[key] = None
            return None
        last_ord, last_str = rels[-1]
        res = (last_ord, last_str, _hits_for_v(last_ord, get_pkg_advs(key)))
        pkg_last_hits_cache[key] = res
        return res

    def get_pkg_vhits(
        key: tuple[str, str],
    ) -> list[tuple[tuple[Any, ...], str, tuple[str, ...]]]:
        cached = pkg_vhits_cache.get(key)
        if cached is not None:
            return cached
        rels = sorted_rels.get(key, [])
        padvs = get_pkg_advs(key)
        if not padvs:
            res = [(vo, vs, ()) for vo, vs in rels]
        else:
            res = [(vo, vs, _hits_for_v(vo, padvs)) for vo, vs in rels]
        pkg_vhits_cache[key] = res
        return res

    def eval_dep_target(
        dep_id: str,
        exps: list[dict[str, Any]],
        target_hits: tuple[str, ...],
    ) -> tuple[int, list[tuple[int, int]], dict[int, int]] | None:
        """Return (overflow_c, sorted_opts_list, cost_map) or None if gain <= 0."""
        feas, next_dt, avg_gap, _ew = get_dep_feas(dep_id)
        if not feas:
            return None
        crit = deployments[dep_id]["criticality"]

        if not target_hits:
            exp_terms = [(get_adv_prefix(e["advisory_id"]), e["fix_by"] - day + 1) for e in exps]
            acc = 0
            last_daily = 0
            for (p_arr, s_last), split in exp_terms:
                if horizon <= split:
                    acc += p_arr[horizon]
                elif split <= 0:
                    acc += 5 * p_arr[horizon]
                else:
                    acc += 5 * p_arr[horizon] - 4 * p_arr[split]
                last_daily += s_last * 5 if horizon > split else s_last
            acc *= crit
            if acc <= 0:
                return None
            last_daily *= crit
            extra_tail = float(next_dt - horizon) + avg_gap * 0.5 if (feas == [0] and next_dt > horizon) else avg_gap
            overflow_c = acc + int(round(max(0, last_daily) * extra_tail))
            opts_list: list[tuple[int, int]] = []
            cmap: dict[int, int] = {}
            for t in feas:
                if t == 0:
                    opts_list.append((0, 0))
                    cmap[0] = 0
                else:
                    ct = 0
                    for (p_arr, _sl), split in exp_terms:
                        if t <= split:
                            ct += p_arr[t]
                        elif split <= 0:
                            ct += 5 * p_arr[t]
                        else:
                            ct += 5 * p_arr[t] - 4 * p_arr[split]
                    v_ct = ct * crit
                    opts_list.append((t, v_ct))
                    cmap[t] = v_ct
            return overflow_c, opts_list, cmap

        open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
        hit_set = set(target_hits)
        if not any(aid not in hit_set for aid in open_fb):
            return None

        delta_terms: list[tuple[tuple[list[int], int], int, int]] = []
        for aid, fb in open_fb.items():
            if aid not in hit_set:
                delta_terms.append((get_adv_prefix(aid), fb - day + 1, 1))
        for aid in target_hits:
            if aid not in open_fb:
                fb_new = fix_by_for(day, advisories[aid]["severity"])
                delta_terms.append((get_adv_prefix(aid), fb_new - day + 1, -1))

        gain = 0
        last_daily = 0
        for (p_arr, s_last), split, sign in delta_terms:
            if horizon <= split:
                c_h = p_arr[horizon]
            elif split <= 0:
                c_h = 5 * p_arr[horizon]
            else:
                c_h = 5 * p_arr[horizon] - 4 * p_arr[split]
            gain += sign * c_h
            last_daily += sign * (s_last * 5 if horizon > split else s_last)
        gain *= crit
        if gain <= 0:
            return None
        last_daily *= crit
        extra_tail = float(next_dt - horizon) + avg_gap * 0.5 if (feas == [0] and next_dt > horizon) else avg_gap
        overflow_c = gain + int(round(max(0, last_daily) * extra_tail))
        opts_list = []
        cmap = {}
        for t in feas:
            if t == 0:
                opts_list.append((0, 0))
                cmap[0] = 0
            else:
                ct = 0
                for (p_arr, _sl), split, sign in delta_terms:
                    if t <= split:
                        c_t = p_arr[t]
                    elif split <= 0:
                        c_t = 5 * p_arr[t]
                    else:
                        c_t = 5 * p_arr[t] - 4 * p_arr[split]
                    ct += sign * c_t
                v_ct = ct * crit
                opts_list.append((t, v_ct))
                cmap[t] = v_ct
        return overflow_c, opts_list, cmap

    # 1. Group open exposures by (dep_id, eco, pkg) and by (eco, pkg)
    open_by_triple: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for e in open_exposures:
        open_by_triple.setdefault((e["deployment_id"], e["ecosystem"], e["package"]), []).append(e)

    by_pkg: dict[tuple[str, str], list[tuple[str, list[dict[str, Any]]]]] = {}
    for (dep_id, eco, pkg) in sorted(open_by_triple):
        by_pkg.setdefault((eco, pkg), []).append((dep_id, open_by_triple[(dep_id, eco, pkg)]))

    ssp_meta: list[tuple[str, str, str, str]] = []
    ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
    bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, int, dict[int, int]]]] = {}

    for key in sorted(by_pkg):
        eco, pkg = key
        dep_exps = by_pkg[key]
        last_info = get_pkg_last_hit(key)
        if last_info is None:
            continue
        last_ord, last_str, last_hits = last_info

        if eco == "plain":
            for dep_id, exps in dep_exps:
                dep = deployments.get(dep_id)
                if dep is None:
                    continue
                running = dep["packages"].get(key)
                if running is None:
                    continue
                run_ord = order(eco, running)
                if last_ord <= run_ord:
                    continue
                if not last_hits:
                    ev = eval_dep_target(dep_id, exps, ())
                    if ev is not None:
                        ssp_meta.append((dep_id, eco, pkg, last_str))
                        ssp_opts.append((ev[0], ev[1]))
                else:
                    vhits = get_pkg_vhits(key)
                    open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
                    best_c: tuple[tuple[int, int, int], str, tuple[str, ...]] | None = None
                    for idx, (vo, vs, hits) in enumerate(vhits):
                        if vo <= run_ord:
                            continue
                        hset = set(hits)
                        if not any(aid not in hset for aid in open_fb):
                            continue
                        res_l = 0
                        for aid in hits:
                            fb = open_fb.get(aid) or fix_by_for(day, advisories[aid]["severity"])
                            p_arr, _ = get_adv_prefix(aid)
                            split = fb - day + 1
                            if horizon <= split:
                                res_l += p_arr[horizon]
                            elif split <= 0:
                                res_l += 5 * p_arr[horizon]
                            else:
                                res_l += 5 * p_arr[horizon] - 4 * p_arr[split]
                        ck = (-res_l, -len(hits), idx)
                        if best_c is None or ck > best_c[0]:
                            best_c = (ck, vs, hits)
                    if best_c is not None:
                        ev = eval_dep_target(dep_id, exps, best_c[2])
                        if ev is not None:
                            ssp_meta.append((dep_id, eco, pkg, best_c[1]))
                            ssp_opts.append((ev[0], ev[1]))
            continue

        # Non-plain package: build candidate target bundles
        if not last_hits:
            members: list[tuple[str, int, dict[int, int]]] = []
            for dep_id, exps in dep_exps:
                dep = deployments.get(dep_id)
                if dep is None:
                    continue
                running = dep["packages"].get(key)
                if running is None or last_ord <= order(eco, running):
                    continue
                ev = eval_dep_target(dep_id, exps, ())
                if ev is not None:
                    members.append((dep_id, ev[0], ev[2]))
            if members:
                bundles[(eco, pkg, last_str, last_ord)] = members
        else:
            vhits = get_pkg_vhits(key)
            cand_targets: dict[tuple[Any, ...], tuple[str, tuple[str, ...]]] = {}
            for vo, vs, hits in reversed(vhits):
                if not hits:
                    cand_targets[vo] = (vs, hits)
                    break
            for dep_id, exps in dep_exps:
                dep = deployments.get(dep_id)
                if dep is None:
                    continue
                running = dep["packages"].get(key)
                if running is None:
                    continue
                run_ord = order(eco, running)
                open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
                best_cb: tuple[tuple[int, int, int], str, tuple[Any, ...], tuple[str, ...]] | None = None
                for idx, (vo, vs, hits) in enumerate(vhits):
                    if vo <= run_ord:
                        continue
                    hset = set(hits)
                    if not any(aid not in hset for aid in open_fb):
                        continue
                    res_l = 0
                    for aid in hits:
                        fb = open_fb.get(aid) or fix_by_for(day, advisories[aid]["severity"])
                        p_arr, _ = get_adv_prefix(aid)
                        split = fb - day + 1
                        if horizon <= split:
                            res_l += p_arr[horizon]
                        elif split <= 0:
                            res_l += 5 * p_arr[horizon]
                        else:
                            res_l += 5 * p_arr[horizon] - 4 * p_arr[split]
                    ck = (-res_l, -len(hits), idx)
                    if best_cb is None or ck > best_cb[0]:
                        best_cb = (ck, vs, vo, hits)
                if best_cb is not None:
                    cand_targets[best_cb[2]] = (best_cb[1], best_cb[3])

            for target_ord in sorted(cand_targets):
                target_str, target_hits = cand_targets[target_ord]
                members = []
                for dep_id, exps in dep_exps:
                    dep = deployments.get(dep_id)
                    if dep is None:
                        continue
                    running = dep["packages"].get(key)
                    if running is None or target_ord <= order(eco, running):
                        continue
                    ev = eval_dep_target(dep_id, exps, target_hits)
                    if ev is not None:
                        members.append((dep_id, ev[0], ev[2]))
                if members:
                    bundles[(eco, pkg, target_str, target_ord)] = members

    # 2. Joint Incremental Exact-SSP (plain jobs) + Submodular Shared-Bundle Facility Location
    ssp = _IncrementalSSP(ssp_opts, caps, horizon)
    slot_price = ssp.exact_slot_prices()

    b_keys = sorted(bundles.keys(), key=lambda k: (k[0], k[1], k[3], k[2]))
    b_mems = [bundles[k] for k in b_keys]
    n_b = len(b_keys)
    b_open: list[set[int]] = [set() for _ in range(n_b)]
    b_cur: list[list[int]] = [[ov for _, ov, _ in mems] for mems in b_mems]
    b_by_t: list[list[list[tuple[int, int]]]] = []
    for mems in b_mems:
        bt: list[list[tuple[int, int]]] = [[] for _ in range(horizon)]
        for mi, (_d, _ov, cmap) in enumerate(mems):
            for t, ct in cmap.items():
                bt[t].append((mi, ct))
        b_by_t.append(bt)

    def eval_bundle(bi: int, open_set: set[int]) -> int:
        if not open_set:
            return 0
        tot = 0
        for _d, ov, cmap in b_mems[bi]:
            best_c = ov
            for t in open_set:
                ct = cmap.get(t)
                if ct is not None and ct < best_c:
                    best_c = ct
            tot += ov - best_c
        return tot

    b_heap: list[tuple[int, int, int]] = []
    for bi in range(n_b):
        bt = b_by_t[bi]
        cur = b_cur[bi]
        for t in range(horizon):
            if ssp.cap[t] <= 0 or not bt[t]:
                continue
            mg = 0
            for mi, ct in bt[t]:
                if ct < cur[mi]:
                    mg += cur[mi] - ct
            net = mg - slot_price[t]
            if net > 0:
                b_heap.append((-net, bi, t))
    heapq.heapify(b_heap)

    while b_heap:
        neg_net, bi, t = heapq.heappop(b_heap)
        if ssp.cap[t] <= 0 or t in b_open[bi]:
            continue
        cur = b_cur[bi]
        mg = 0
        for mi, ct in b_by_t[bi][t]:
            if ct < cur[mi]:
                mg += cur[mi] - ct
        net = mg - slot_price[t]
        if net <= 0:
            continue
        if net < -neg_net:
            heapq.heappush(b_heap, (-net, bi, t))
            continue

        b_open[bi].add(t)
        for mi, ct in b_by_t[bi][t]:
            if ct < cur[mi]:
                cur[mi] = ct
        old_cnt = ssp.count[t]
        ssp.shrink_cap(t)
        if old_cnt >= ssp.cap[t]:
            slot_price = ssp.exact_slot_prices()

    # 3. Cross-day shift & Day-0 1-swap refinement for bundles
    t0_bundles = [bi for bi in range(n_b) if 0 in b_open[bi]]
    t0_plains = [j for j, a in enumerate(ssp.assign) if a == 0]

    if len(t0_bundles) + len(t0_plains) >= slots and t0_bundles:
        for _pass in range(3):
            drop_losses: list[tuple[int, int, int]] = []
            for bi in t0_bundles:
                without0 = b_open[bi] - {0}
                base_v = eval_bundle(bi, without0)
                loss_drop = eval_bundle(bi, b_open[bi]) - base_v
                best_shift = 0
                best_t = -1
                for t_alt in range(1, horizon):
                    if ssp.cap[t_alt] > 0 and t_alt not in without0 and b_by_t[bi][t_alt]:
                        g_alt = eval_bundle(bi, without0 | {t_alt}) - base_v - slot_price[t_alt]
                        if g_alt > best_shift:
                            best_shift = g_alt
                            best_t = t_alt
                drop_losses.append((loss_drop - best_shift, bi, best_t))

            min_drop, bi_out, shift_t = min(drop_losses)
            best_in_gain = min_drop
            bi_in_best = -1
            for bi in range(n_b):
                if 0 in b_open[bi] or not b_by_t[bi][0]:
                    continue
                g_in = eval_bundle(bi, b_open[bi] | {0}) - eval_bundle(bi, b_open[bi])
                if g_in > best_in_gain:
                    best_in_gain = g_in
                    bi_in_best = bi
            if bi_in_best == -1:
                break
            b_open[bi_out].remove(0)
            t0_bundles.remove(bi_out)
            if shift_t != -1 and ssp.cap[shift_t] > 0:
                b_open[bi_out].add(shift_t)
                ssp.shrink_cap(shift_t)
                slot_price = ssp.exact_slot_prices()
                t0_plains = [j for j, a in enumerate(ssp.assign) if a == 0]
            b_open[bi_in_best].add(0)
            t0_bundles.append(bi_in_best)

    # 4. Compute safe preventive values (for 0-slot piggybacking & spare-slot fill ONLY)
    prev_bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, float]]] = {}
    prev_plains: list[tuple[float, str, str, str, str, tuple[Any, ...]]] = []

    if eligible_today:
        in_win_pkgs: set[tuple[str, str]] = set()
        for dep in eligible_today.values():
            in_win_pkgs.update(dep["packages"].keys())

        pkg_installs: dict[tuple[str, str], int] = {}
        total_installs = 0
        for dep in deployments.values():
            for key in dep["packages"]:
                pkg_installs[key] = pkg_installs.get(key, 0) + 1
                total_installs += 1

        yanked_map = (history or {}).get("yanked_releases") or {}
        pkg_safe_latest: dict[
            tuple[str, str], tuple[int, tuple[Any, ...], str, int, list[tuple[Any, ...]]]
        ] = {}

        for key in sorted(in_win_pkgs):
            rels = sorted_rels.get(key)
            if not rels or len(rels) < 2:
                continue
            # Check pending unreleased fix for this package
            max_rel = rels[-1][0]
            has_pending = False
            for _aid, _adv, pr in get_pkg_advs(key):
                for _intro, fixed in pr:
                    if fixed is not None and fixed > max_rel:
                        has_pending = True
                        break
                if has_pending:
                    break
            if has_pending:
                continue

            all_ords = [vo for vo, _ in rels]
            yanked_list = yanked_map.get(key)
            if yanked_list:
                eco = key[0]
                seen_o = set(all_ords)
                for yv in yanked_list:
                    yo = order(eco, yv)
                    if yo not in seen_o:
                        seen_o.add(yo)
                        all_ords.append(yo)
                all_ords.sort()
            L = len(all_ords)
            if L < 2:
                continue
            last_info = get_pkg_last_hit(key)
            if last_info is not None and not last_info[2]:
                s_idx = bisect.bisect_left(all_ords, last_info[0])
                pkg_safe_latest[key] = (s_idx, last_info[0], last_info[1], L, all_ords)
                continue
            vhits = get_pkg_vhits(key)
            for vo, vs, hits in reversed(vhits):
                if not hits:
                    s_idx = bisect.bisect_left(all_ords, vo)
                    if s_idx > 0:
                        pkg_safe_latest[key] = (s_idx, vo, vs, L, all_ords)
                    break

        if pkg_safe_latest:
            total_advs = len(advisories)
            fleet_adv_rate = max(1.0, total_advs / max(1.0, float(day + 1))) if total_advs > 0 else 4.0
            n_pkgs = max(1, len(sorted_rels))
            prior_strength = 8.0
            pkg_rate: dict[tuple[str, str], float] = {}
            for key in pkg_safe_latest:
                obs_adv = len(raw_pkg_advs.get(key, ()))
                prior_share = (
                    pkg_installs[key] / total_installs
                    if (total_installs > 0 and key in pkg_installs)
                    else (1.0 / n_pkgs)
                )
                share = (obs_adv + prior_strength * prior_share) / (total_advs + prior_strength)
                pkg_rate[key] = fleet_adv_rate * share

            avg_sev = (
                (sum(a["severity"] for a in advisories.values()) + 650.0) / (total_advs + 10.0)
                if total_advs
                else 65.0
            )
            p1_cache: dict[tuple[int, int], float] = {}

            def get_p1(L: int, k: int) -> float:
                if L < 3:
                    return 0.5 if k < L - 1 else 0.0
                if k >= L - 1:
                    return 0.0
                ck = (L, k)
                v = p1_cache.get(ck)
                if v is not None:
                    return v
                denom = L - 2
                s_val = sum((L - 1 - k) / (L - 1 - i) for i in range(min(k + 1, denom))) / denom
                p1_cache[ck] = s_val
                return s_val

            for dep_id, dep in eligible_today.items():
                crit = dep["criticality"]
                _feas, gap, _avg_gap, ewait = get_dep_feas(dep_id)
                imm_c1 = 0.5 * gap * (gap - 1)
                ongoing_c1 = 10.0 * ewait
                c2_pen = 10.0 * (2.0 + ewait)
                base_factor = crit * avg_sev * 1.45

                for key in sorted(dep["packages"]):
                    eco, pkg = key
                    if (dep_id, eco, pkg) in open_by_triple:
                        continue
                    sinfo = pkg_safe_latest.get(key)
                    if sinfo is None:
                        continue
                    safe_idx, safe_ord, safe_str, L, all_ords = sinfo
                    run_ord = order(eco, dep["packages"][key])
                    if safe_ord <= run_ord:
                        continue
                    run_idx = bisect.bisect_left(all_ords, run_ord)
                    if run_idx >= L:
                        run_idx = L - 1
                    delta_p1 = get_p1(L, run_idx) - get_p1(L, safe_idx)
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
                    val = base_factor * pkg_rate[key] * net_days
                    if val <= 0.0:
                        continue
                    if eco == "plain":
                        prev_plains.append((val, dep_id, eco, pkg, safe_str, safe_ord))
                    else:
                        prev_bundles.setdefault((eco, pkg, safe_str, safe_ord), []).append((dep_id, val))

            prev_plains.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))

    # 5. Assemble final plan with 0-slot piggybacking, strict Rule 4, and spare-slot preventive fill
    upgrades: list[dict[str, str]] = []
    chosen_triples: set[tuple[str, str, str]] = set()
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
    used_slots = 0

    def add_upgrade(dep_id: str, eco: str, pkg: str, ver: str, v_ord: tuple[Any, ...]) -> bool:
        nonlocal used_slots
        triple = (dep_id, eco, pkg)
        if triple in chosen_triples:
            return False
        dep = eligible_today.get(dep_id)
        if dep is None:
            return False
        running = dep["packages"].get((eco, pkg))
        if running is None or v_ord <= order(eco, running):
            return False
        need = 1 if eco == "plain" else (0 if (eco, pkg, v_ord) in opened_bundles else 1)
        if used_slots + need > slots:
            return False
        chosen_triples.add(triple)
        used_slots += need
        if eco != "plain":
            opened_bundles.add((eco, pkg, v_ord))
        upgrades.append(
            {"deployment_id": dep_id, "ecosystem": eco, "package": pkg, "version": ver}
        )
        return True

    # 5a. Materialize selected non-plain bundles + 0-slot piggybacking
    for bi in t0_bundles:
        eco, pkg, target_str, target_ord = b_keys[bi]
        if used_slots >= slots and (eco, pkg, target_ord) not in opened_bundles:
            continue
        key = (eco, pkg)
        for dep_id, _ov, cmap in b_mems[bi]:
            if 0 in cmap:
                add_upgrade(dep_id, eco, pkg, target_str, target_ord)

        if (eco, pkg, target_ord) in opened_bundles:
            # 0-slot preventive piggyback for positive-net unexposed peers
            for dep_id, _val in prev_bundles.get((eco, pkg, target_str, target_ord), ()):
                add_upgrade(dep_id, eco, pkg, target_str, target_ord)
            # 0-slot reactive piggyback for any other exposed peers that net-benefit from target_ord
            last_info = get_pkg_last_hit(key)
            if last_info is not None and last_info[0] == target_ord:
                target_hits = last_info[2]
            else:
                target_hits = next((h for vo, _vs, h in get_pkg_vhits(key) if vo == target_ord), ())
            for dep_id, exps in by_pkg.get(key, ()):
                if (dep_id, eco, pkg) in chosen_triples or dep_id not in eligible_today:
                    continue
                running = eligible_today[dep_id]["packages"].get(key)
                if running is None or target_ord <= order(eco, running):
                    continue
                if eval_dep_target(dep_id, exps, target_hits) is not None:
                    add_upgrade(dep_id, eco, pkg, target_str, target_ord)

    # 5b. Materialize selected plain jobs
    for j in t0_plains:
        dep_id, eco, pkg, target_str = ssp_meta[j]
        add_upgrade(dep_id, eco, pkg, target_str, order(eco, target_str))

    # 5c. Strict Rule 4 guarantee: never leave used_slots < slots while any exposure is closable
    if used_slots < slots:
        r4_cands: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []
        for (dep_id, eco, pkg) in sorted(open_by_triple):
            if (dep_id, eco, pkg) in chosen_triples:
                continue
            dep = eligible_today.get(dep_id)
            if dep is None:
                continue
            key = (eco, pkg)
            running = dep["packages"].get(key)
            if running is None:
                continue
            run_ord = order(eco, running)
            if not sorted_rels.get(key):
                continue
            exps = open_by_triple[(dep_id, eco, pkg)]
            best_v: tuple[str, tuple[Any, ...]] | None = None
            last_info = get_pkg_last_hit(key)
            if last_info is not None and last_info[0] > run_ord and not last_info[2]:
                best_v = (last_info[1], last_info[0])
            else:
                vhits = get_pkg_vhits(key)
                open_aids = {e["advisory_id"] for e in exps}
                for vo, vs, hits in reversed(vhits):
                    if vo <= run_ord:
                        break
                    hset = set(hits)
                    if any(aid not in hset for aid in open_aids):
                        best_v = (vs, vo)
                        if not hits:
                            break
            if best_v is not None:
                w = sum(
                    exposure_weight(
                        dep["criticality"],
                        advisories[e["advisory_id"]]["severity"],
                        advisories[e["advisory_id"]].get("exploited_day"),
                        day,
                        e["fix_by"],
                    )
                    for e in exps
                )
                r4_cands.append((-w, dep_id, eco, pkg, best_v[0], best_v[1]))
        r4_cands.sort()
        for _neg_w, dep_id, eco, pkg, target_str, target_ord in r4_cands:
            if used_slots >= slots and (eco == "plain" or (eco, pkg, target_ord) not in opened_bundles):
                continue
            if add_upgrade(dep_id, eco, pkg, target_str, target_ord) and eco != "plain":
                for d2, _val in prev_bundles.get((eco, pkg, target_str, target_ord), ()):
                    add_upgrade(d2, eco, pkg, target_str, target_ord)

    # 5d. Spare-slot preventive fill (ONLY after all closable exposures are handled!)
    if used_slots < slots and (prev_bundles or prev_plains):
        spare_units: list[tuple[float, str, tuple[Any, ...], Any]] = []
        for bkey, pmembers in prev_bundles.items():
            eco, pkg, target_str, target_ord = bkey
            if (eco, pkg, target_ord) in opened_bundles:
                for dep_id, _val in pmembers:
                    add_upgrade(dep_id, eco, pkg, target_str, target_ord)
                continue
            tot = sum(val for dep_id, val in pmembers if (dep_id, eco, pkg) not in chosen_triples)
            if tot > 0.0:
                spare_units.append((tot, "bundle", (eco, pkg, target_str), (bkey, pmembers)))
        for val, dep_id, eco, pkg, safe_str, safe_ord in prev_plains:
            if (dep_id, eco, pkg) not in chosen_triples:
                spare_units.append((val, "plain", (dep_id, eco, pkg), (dep_id, eco, pkg, safe_str, safe_ord)))
        spare_units.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _val, kind, _tk, payload in spare_units:
            if used_slots >= slots:
                break
            if kind == "bundle":
                bkey, pmembers = payload
                eco, pkg, target_str, target_ord = bkey
                for dep_id, _v in pmembers:
                    add_upgrade(dep_id, eco, pkg, target_str, target_ord)
            else:
                dep_id, eco, pkg, safe_str, safe_ord = payload
                add_upgrade(dep_id, eco, pkg, safe_str, safe_ord)

    return upgrades
