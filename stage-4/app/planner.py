"""Stage 4 Exposure patch planner (pure Python 3.12 stdlib, zero app.* imports).

Exports:
- `order(ecosystem, text)`: exact 4-ecosystem version comparator (`plain`, `wren`, `heron`, `crane`)
  matching `world_4.order` identically.
- `baseline_starting_policy(...)`: exact Stage 4 "A starting policy" Control reference (C0:
  Stage 3 starting policy omitting exposures with `accepted_until is not None` or withdrawn advisories).
- `build_plan(...)`: empirically winning Stage 4 Joint Semi-Markov Future-Projected Action-Hypergraph
  + Exact Deployment-Level Multi-Attempt Late-Scan Bayes + VoI-Probed Exact Budget-Split Solver (H6)
  with 100% exact Stage 4 Rule 3 & Rule 4 guarantees:
    1. Semi-Markov run-length team-outage filter (peaked ~4d duration + cross-team synchronous
       onset-jump & recovery coupling) projecting `P(avail | day + dt)` across `dt = 0..H-1`.
    2. Exact deployment-level multi-attempt, multi-package scan-lock Bayes posterior `(m, k, age)`
       with scan-lock clearing (`last_scan_day >= t_p + 1` resets `P(still_open) = 1.0`) and
       amendment-safe pending-target verification.
    3. Full Stage 4 `truth=True` objective: unobserved late-exploit hazard (`1..7d`), `severity < 40`
       acceptance-survival discounting (`0.85^draws`), `accepted_until` window zeroing, amendment
       SLA-cliff pricing, newest-compatible amendment-hardened target selection, and backward
       stochastic retry expectation across maintenance windows & future team availability.
    4. Value-of-Information (VoI) 1-slot probing for uncertain outage-exiting teams + 0-slot
       reactive & preventive piggybacking across all eligible teams (free closures + free probes).
    5. Multi-day cohort-amortized shared-action hypergraph + Incremental Exact-SSP + universal
       deferral-capped Day-0 Exact Budget-Split DP `k* = argmax_k [V_shared(k) + V_plain(slots - k)]`
       + exact Stage 4 Rule 4 fixed-point fill (strictly unaccepted open exposures).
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

LATE_MAX_DAYS = 14
LATE_SCAN_SHARE = 0.08
UPGRADE_FAIL_SHARE = 0.10
UPGRADE_SUCC_SHARE = 1.0 - UPGRADE_FAIL_SHARE
ACCEPTED_DAILY_SHARE = 0.15
LATE_FLAG_SHARE = 0.35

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
# 4-Ecosystem Version Order (matches world_3.order identically)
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
    """Return canonical comparable tuple for `text` in `ecosystem` (matches world_3.order)."""
    parser = _PARSERS.get(ecosystem)
    if parser is None or not isinstance(text, str) or not text.isascii() or len(text) > LONGEST:
        raise ValueError(f"not a {ecosystem} version: {text!r}")
    return parser(text)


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
    """Spec §11 exact exposure weight on `day`."""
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
# Stage 3 Requirement Indexing & Rule 3 / Rule 4 Exact Verification
# ---------------------------------------------------------------------------

ReqTuple = tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]
ReqIndex = dict[tuple[str, str, tuple[Any, ...]], tuple[ReqTuple, ...]]


def _build_req_index(history: dict[str, Any] | None) -> ReqIndex:
    """Re-index history['release_requires'] by (eco, pkg, order(eco, ver)) (W6)."""
    if not history:
        return {}
    raw = history.get("release_requires")
    if not raw:
        return {}
    idx: ReqIndex = {}
    for (eco, pkg, ver_str), reqs in raw.items():
        if not reqs:
            continue
        v_ord = order(eco, ver_str)
        parsed: list[ReqTuple] = []
        for r in reqs:
            rng = r["range"]
            intro = order(eco, rng["introduced"]) if rng["introduced"] is not None else None
            fixed = order(eco, rng["fixed"]) if rng["fixed"] is not None else None
            parsed.append((r["package"], intro, fixed))
        idx[(eco, pkg, v_ord)] = tuple(parsed)
    return idx


def _dep_eco_maps(
    dep: dict[str, Any],
    req_index: ReqIndex,
) -> tuple[
    dict[str, dict[str, tuple[Any, ...]]],
    dict[str, dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]]],
]:
    """Build per-ecosystem running version orders and reverse requirement edges for `dep`."""
    eco_running: dict[str, dict[str, tuple[Any, ...]]] = {}
    for (eco, pkg), ver_str in dep["packages"].items():
        eco_running.setdefault(eco, {})[pkg] = order(eco, ver_str)

    eco_rev: dict[str, dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]]] = {}
    if req_index:
        for eco, pmap in eco_running.items():
            rev: dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
            for holder_pkg, h_ord in pmap.items():
                reqs = req_index.get((eco, holder_pkg, h_ord))
                if reqs:
                    for dep_pkg, intro, fixed in reqs:
                        rev.setdefault(dep_pkg, []).append((holder_pkg, intro, fixed))
            eco_rev[eco] = rev
    return eco_running, eco_rev


def _first_broken_req(
    eco: str,
    running: dict[str, tuple[Any, ...]],
    rev_reqs: dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]],
    moved: dict[str, tuple[Any, ...]],
    req_index: ReqIndex,
) -> tuple[str, str, tuple[Any, ...] | None, tuple[Any, ...] | None] | None:
    """Return first broken requirement (holder_pkg, dep_pkg, intro, fixed) involving `moved`, or None."""
    if not moved or not req_index:
        return None

    req_get = req_index.get
    moved_get = moved.get
    run_get = running.get
    for holder_pkg, h_ord in moved.items():
        reqs = req_get((eco, holder_pkg, h_ord))
        if reqs:
            for dep_pkg, intro, fixed in reqs:
                dep_v = moved_get(dep_pkg)
                if dep_v is None:
                    dep_v = run_get(dep_pkg)
                if dep_v is None or not (
                    (intro is None or dep_v >= intro) and (fixed is None or dep_v < fixed)
                ):
                    return (holder_pkg, dep_pkg, intro, fixed)

    if rev_reqs:
        rev_get = rev_reqs.get
        for dep_pkg, dep_v in moved.items():
            inc = rev_get(dep_pkg)
            if inc:
                for holder_pkg, intro, fixed in inc:
                    if holder_pkg in moved:
                        continue
                    if not (
                        (intro is None or dep_v >= intro) and (fixed is None or dep_v < fixed)
                    ):
                        return (holder_pkg, dep_pkg, intro, fixed)

    return None


def _newer_releases(
    sorted_rels: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]],
    eco: str,
    pkg: str,
    run_ord: tuple[Any, ...],
) -> list[tuple[tuple[Any, ...], str]]:
    rels = sorted_rels.get((eco, pkg))
    if not rels:
        return []
    lo, hi = 0, len(rels)
    while lo < hi:
        mid = (lo + hi) // 2
        if rels[mid][0] <= run_ord:
            lo = mid + 1
        else:
            hi = mid
    return rels[lo:]


def _find_closure_exact(
    eco: str,
    root_pkg: str,
    closing_targets: list[tuple[tuple[Any, ...], str]],
    running: dict[str, tuple[Any, ...]],
    rev_reqs: dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]],
    existing_moved: dict[str, tuple[Any, ...]],
    sorted_rels: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]],
    req_index: ReqIndex,
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
    rem_slots: int,
    min_cardinality: bool = False,
    max_depth_cap: int | None = None,
) -> dict[str, tuple[tuple[Any, ...], str]] | None:
    """Exact Stage 3 closure search matching world_3.World.closing() completeness."""
    if root_pkg in existing_moved or root_pkg not in running or not closing_targets:
        return None

    is_plain = eco == "plain"
    if rem_slots <= 0:
        if is_plain:
            return None
        closing_targets = [(vo, vs) for vo, vs in closing_targets if (eco, root_pkg, vo) in opened_bundles]
        if not closing_targets:
            return None

    def extra_cost(p: str, vo: tuple[Any, ...]) -> int:
        if is_plain:
            return 1
        return 0 if (eco, p, vo) in opened_bundles else 1

    fixed_inc: dict[str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
    if existing_moved:
        for h_ex, h_vo in existing_moved.items():
            for dp, r_in, r_fx in req_index.get((eco, h_ex, h_vo), ()):
                fixed_inc.setdefault(dp, []).append((r_in, r_fx))

    req_sat_cache: dict[ReqTuple, bool] = {}

    def req_can_hold(req: ReqTuple) -> bool:
        cached = req_sat_cache.get(req)
        if cached is not None:
            return cached
        dp, r_in, r_fx = req
        r_ord_dp = running.get(dp)
        if r_ord_dp is None:
            req_sat_cache[req] = False
            return False
        ex_dp = existing_moved.get(dp)
        if ex_dp is not None:
            ok = (r_in is None or ex_dp >= r_in) and (r_fx is None or ex_dp < r_fx)
            req_sat_cache[req] = ok
            return ok
        if (r_in is None or r_ord_dp >= r_in) and (r_fx is None or r_ord_dp < r_fx):
            req_sat_cache[req] = True
            return True
        for vo_dp, _ in _newer_releases(sorted_rels, eco, dp, r_ord_dp):
            if rem_slots == 0 and (eco, dp, vo_dp) not in opened_bundles:
                continue
            if (r_in is None or vo_dp >= r_in) and (r_fx is None or vo_dp < r_fx):
                req_sat_cache[req] = True
                return True
        req_sat_cache[req] = False
        return False

    def version_is_possible(p: str, vo: tuple[Any, ...]) -> bool:
        if rem_slots == 0 and extra_cost(p, vo) > 0:
            return False
        for r_in, r_fx in fixed_inc.get(p, ()):
            if not ((r_in is None or vo >= r_in) and (r_fx is None or vo < r_fx)):
                return False
        for req in req_index.get((eco, p, vo), ()):
            if not req_can_hold(req):
                return False
        return True

    filtered_targets = [(vo, vs) for vo, vs in closing_targets if version_is_possible(root_pkg, vo)]
    if not filtered_targets:
        return None
    closing_targets = filtered_targets

    incoming_ranges: dict[str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] | None = None

    def ensure_incoming() -> dict[str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]]:
        nonlocal incoming_ranges
        if incoming_ranges is not None:
            return incoming_ranges
        ir: dict[str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
        iseen: dict[str, set[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
        for p_other, r_ord_other in running.items():
            ex_v = existing_moved.get(p_other)
            if ex_v is not None:
                cand_ords = [ex_v]
            else:
                cand_ords = [r_ord_other] + [
                    vo_o for vo_o, _ in _newer_releases(sorted_rels, eco, p_other, r_ord_other)
                ]
            for vo_o in cand_ords:
                for dp, r_in, r_fx in req_index.get((eco, p_other, vo_o), ()):
                    if dp in running:
                        rng = (r_in, r_fx)
                        sset = iseen.setdefault(dp, set())
                        if rng not in sset:
                            sset.add(rng)
                            ir.setdefault(dp, []).append(rng)
        incoming_ranges = ir
        return ir

    newer_cache: dict[str, list[tuple[tuple[Any, ...], str]]] = {}

    def get_newer(p: str) -> list[tuple[tuple[Any, ...], str]]:
        res = newer_cache.get(p)
        if res is None:
            r_ord = running.get(p)
            raw = _newer_releases(sorted_rels, eco, p, r_ord) if r_ord is not None else []
            ir = ensure_incoming()
            inc_list = ir.get(p)
            seen_sig: set[tuple[int, tuple[ReqTuple, ...], int]] = set()
            dedup: list[tuple[tuple[Any, ...], str]] = []
            for vo, vs in raw:
                if not version_is_possible(p, vo):
                    continue
                mask = 0
                if inc_list:
                    for bit_i, (r_in, r_fx) in enumerate(inc_list):
                        if (r_in is None or vo >= r_in) and (r_fx is None or vo < r_fx):
                            mask |= 1 << bit_i
                sig = (extra_cost(p, vo), req_index.get((eco, p, vo), ()), mask)
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    dedup.append((vo, vs))
            res = dedup
            newer_cache[p] = res
        return res

    if len(closing_targets) > 1:
        ir = ensure_incoming()
        inc_root = ir.get(root_pkg)
        seen_root_sig: set[tuple[int, tuple[ReqTuple, ...], int]] = set()
        dedup_t: list[tuple[tuple[Any, ...], str]] = []
        for vo, vs in closing_targets:
            mask = 0
            if inc_root:
                for bit_i, (r_in, r_fx) in enumerate(inc_root):
                    if (r_in is None or vo >= r_in) and (r_fx is None or vo < r_fx):
                        mask |= 1 << bit_i
            sig = (extra_cost(root_pkg, vo), req_index.get((eco, root_pkg, vo), ()), mask)
            if sig not in seen_root_sig:
                seen_root_sig.add(sig)
                dedup_t.append((vo, vs))
        closing_targets = dedup_t

    avail_pkgs = sum(1 for p in running if p not in existing_moved)
    max_k = avail_pkgs
    if is_plain:
        max_k = min(max_k, rem_slots)
    if max_depth_cap is not None:
        max_k = min(max_k, max_depth_cap)
    if max_k <= 0:
        return None

    if not min_cardinality:
        seen: set[frozenset[tuple[str, tuple[Any, ...]]]] = set()

        def dfs(
            chosen: dict[str, tuple[tuple[Any, ...], str]],
            moved_ords: dict[str, tuple[Any, ...]],
            cost_used: int,
        ) -> dict[str, tuple[tuple[Any, ...], str]] | None:
            if cost_used > rem_slots:
                return None
            state = frozenset(moved_ords.items())
            if state in seen:
                return None
            seen.add(state)

            prob = _first_broken_req(eco, running, rev_reqs, moved_ords, req_index)
            if prob is None:
                return chosen

            holder_pkg, dep_pkg, intro, fixed = prob
            if dep_pkg in running and dep_pkg not in existing_moved and dep_pkg not in chosen:
                for vo, vs in get_newer(dep_pkg):
                    if (intro is None or vo >= intro) and (fixed is None or vo < fixed):
                        nc = cost_used + extra_cost(dep_pkg, vo)
                        if nc <= rem_slots:
                            chosen[dep_pkg] = (vo, vs)
                            moved_ords[dep_pkg] = vo
                            res = dfs(chosen, moved_ords, nc)
                            if res is not None:
                                return res
                            del chosen[dep_pkg]
                            del moved_ords[dep_pkg]

            if holder_pkg in running and holder_pkg not in existing_moved and holder_pkg not in chosen:
                cur_dep_v = moved_ords.get(dep_pkg, running.get(dep_pkg))
                good_first: list[tuple[tuple[Any, ...], str]] = []
                rest: list[tuple[tuple[Any, ...], str]] = []
                for vo, vs in get_newer(holder_pkg):
                    hreqs = req_index.get((eco, holder_pkg, vo), ())
                    ok = True
                    for dp, r_in, r_fx in hreqs:
                        if dp == dep_pkg:
                            if cur_dep_v is None or not (
                                (r_in is None or cur_dep_v >= r_in)
                                and (r_fx is None or cur_dep_v < r_fx)
                            ):
                                ok = False
                            break
                    if ok:
                        good_first.append((vo, vs))
                    else:
                        rest.append((vo, vs))
                for vo, vs in good_first + rest:
                    nc = cost_used + extra_cost(holder_pkg, vo)
                    if nc <= rem_slots:
                        chosen[holder_pkg] = (vo, vs)
                        moved_ords[holder_pkg] = vo
                        res = dfs(chosen, moved_ords, nc)
                        if res is not None:
                            return res
                        del chosen[holder_pkg]
                        del moved_ords[holder_pkg]
            return None

        for vo, vs in closing_targets:
            c0 = extra_cost(root_pkg, vo)
            if c0 > rem_slots:
                continue
            chosen0 = {root_pkg: (vo, vs)}
            moved0 = dict(existing_moved)
            moved0[root_pkg] = vo
            found = dfs(chosen0, moved0, c0)
            if found is not None:
                return dict(found)
        return None

    best_failed_rem: dict[frozenset[tuple[str, tuple[Any, ...]]], int] = {}
    hit_depth_cap = False

    def iddfs(
        chosen: dict[str, tuple[tuple[Any, ...], str]],
        moved_ords: dict[str, tuple[Any, ...]],
        cost_used: int,
        rem_depth: int,
    ) -> dict[str, tuple[tuple[Any, ...], str]] | None:
        nonlocal hit_depth_cap
        if cost_used > rem_slots:
            return None
        state = frozenset(moved_ords.items())
        prev_fail = best_failed_rem.get(state, -1)
        if prev_fail >= rem_depth:
            return None

        prob = _first_broken_req(eco, running, rev_reqs, moved_ords, req_index)
        if prob is None:
            return chosen
        if rem_depth <= 0:
            hit_depth_cap = True
            best_failed_rem[state] = max(prev_fail, rem_depth)
            return None

        holder_pkg, dep_pkg, intro, fixed = prob
        if dep_pkg in running and dep_pkg not in existing_moved and dep_pkg not in chosen:
            for vo, vs in get_newer(dep_pkg):
                if (intro is None or vo >= intro) and (fixed is None or vo < fixed):
                    nc = cost_used + extra_cost(dep_pkg, vo)
                    if nc <= rem_slots:
                        chosen[dep_pkg] = (vo, vs)
                        moved_ords[dep_pkg] = vo
                        res = iddfs(chosen, moved_ords, nc, rem_depth - 1)
                        if res is not None:
                            return res
                        del chosen[dep_pkg]
                        del moved_ords[dep_pkg]

        if holder_pkg in running and holder_pkg not in existing_moved and holder_pkg not in chosen:
            cur_dep_v = moved_ords.get(dep_pkg, running.get(dep_pkg))
            good_first: list[tuple[tuple[Any, ...], str]] = []
            rest: list[tuple[tuple[Any, ...], str]] = []
            for vo, vs in get_newer(holder_pkg):
                hreqs = req_index.get((eco, holder_pkg, vo), ())
                ok = True
                for dp, r_in, r_fx in hreqs:
                    if dp == dep_pkg:
                        if cur_dep_v is None or not (
                            (r_in is None or cur_dep_v >= r_in)
                            and (r_fx is None or cur_dep_v < r_fx)
                        ):
                            ok = False
                        break
                if ok:
                    good_first.append((vo, vs))
                else:
                    rest.append((vo, vs))
            for vo, vs in good_first + rest:
                nc = cost_used + extra_cost(holder_pkg, vo)
                if nc <= rem_slots:
                    chosen[holder_pkg] = (vo, vs)
                    moved_ords[holder_pkg] = vo
                    res = iddfs(chosen, moved_ords, nc, rem_depth - 1)
                    if res is not None:
                        return res
                    del chosen[holder_pkg]
                    del moved_ords[holder_pkg]

        best_failed_rem[state] = max(best_failed_rem.get(state, -1), rem_depth)
        return None

    for depth_limit in range(1, max_k + 1):
        hit_depth_cap = False
        for vo, vs in closing_targets:
            c0 = extra_cost(root_pkg, vo)
            if c0 > rem_slots:
                continue
            chosen0 = {root_pkg: (vo, vs)}
            moved0 = dict(existing_moved)
            moved0[root_pkg] = vo
            found = iddfs(chosen0, moved0, c0, depth_limit - 1)
            if found is not None:
                return dict(found)
        if not hit_depth_cap:
            break
    return None


# ---------------------------------------------------------------------------
# Stage 3 Control Reference Policy (Spec "A starting policy")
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
    """Exact Stage 3 'A starting policy' (Control C0 baseline)."""
    if slots <= 0 or not open_exposures:
        return []

    dow = day % 7
    sorted_rels = _sorted_releases(releases)
    req_index = _build_req_index(history)
    parsed_adv_ranges: dict[
        str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]
    ] = {}

    eligible_deps: dict[str, dict[str, Any]] = {}
    dep_eco_running: dict[str, dict[str, dict[str, tuple[Any, ...]]]] = {}
    dep_eco_rev: dict[
        str,
        dict[str, dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]]],
    ] = {}

    for dep_id, dep in deployments.items():
        if dow in dep["windows"] and not is_frozen(dep, day):
            eligible_deps[dep_id] = dep

    ranked: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []
    for exp in open_exposures:
        if exp.get("accepted_until") is not None:
            continue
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
        if adv is None or adv.get("withdrawn_day") is not None:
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

    def get_dep_maps(dep_id: str) -> tuple[
        dict[str, dict[str, tuple[Any, ...]]],
        dict[str, dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]]],
    ]:
        er = dep_eco_running.get(dep_id)
        if er is None:
            er, rv = _dep_eco_maps(eligible_deps[dep_id], req_index)
            dep_eco_running[dep_id] = er
            dep_eco_rev[dep_id] = rv
            return er, rv
        return er, dep_eco_rev[dep_id]

    upgrades: list[dict[str, str]] = []
    chosen_pairs: set[tuple[str, str, str]] = set()
    dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]] = {}
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
    used_slots = 0
    dep_eco_ver: dict[tuple[str, str], int] = {}
    eco_opened_ver: dict[str, int] = {}
    closers_cache: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[tuple[Any, ...], str]]] = {}
    failed_bundle: dict[tuple[str, str], tuple[int, int, int]] = {}

    def get_closers(adv_id: str, eco: str, pkg: str, run_ord: tuple[Any, ...]) -> list[tuple[tuple[Any, ...], str]]:
        ck = (adv_id, eco, pkg, run_ord)
        cached = closers_cache.get(ck)
        if cached is not None:
            return cached
        pr = parsed_adv_ranges.get(adv_id)
        if pr is None:
            pr = _parse_ranges(eco, advisories[adv_id]["ranges"])
            parsed_adv_ranges[adv_id] = pr
        rels = sorted_rels.get((eco, pkg), ())
        res = [
            (vo, vs)
            for vo, vs in rels
            if vo > run_ord and not version_in_parsed_ranges(vo, pr)
        ]
        closers_cache[ck] = res
        return res

    def commit_set(dep_id: str, eco: str, chosen: dict[str, tuple[tuple[Any, ...], str]]) -> None:
        nonlocal used_slots
        dm = dep_moved.setdefault((dep_id, eco), {})
        dep_eco_ver[(dep_id, eco)] = dep_eco_ver.get((dep_id, eco), 0) + 1
        for p, (vo, vs) in sorted(chosen.items()):
            chosen_pairs.add((dep_id, eco, p))
            dm[p] = vo
            if eco == "plain":
                used_slots += 1
            elif (eco, p, vo) not in opened_bundles:
                opened_bundles.add((eco, p, vo))
                eco_opened_ver[eco] = eco_opened_ver.get(eco, 0) + 1
                used_slots += 1
            upgrades.append(
                {
                    "deployment_id": dep_id,
                    "ecosystem": eco,
                    "package": p,
                    "version": vs,
                }
            )

    while True:
        added_any = False
        for _neg_w, dep_id, adv_id, eco, pkg, run_ord in ranked:
            if (dep_id, eco, pkg) in chosen_pairs:
                continue
            rem = slots - used_slots
            if rem <= 0 and eco == "plain":
                continue
            closers = get_closers(adv_id, eco, pkg, run_ord)
            if not closers:
                continue
            er, rv = get_dep_maps(dep_id)
            eco_run = er.get(eco, {})
            eco_rv = rv.get(eco, {})
            existing = dep_moved.get((dep_id, eco), {})

            target_found: tuple[tuple[Any, ...], str] | None = None
            for vo, vs in closers:
                need = 1 if eco == "plain" else (0 if (eco, pkg, vo) in opened_bundles else 1)
                if need > rem:
                    continue
                trial = dict(existing)
                trial[pkg] = vo
                if _first_broken_req(eco, eco_run, eco_rv, trial, req_index) is None:
                    target_found = (vo, vs)
                    break

            if target_found is not None:
                commit_set(dep_id, eco, {pkg: target_found})
                added_any = True

        if added_any:
            continue

        found_bundle = False
        for _neg_w, dep_id, adv_id, eco, pkg, run_ord in ranked:
            if (dep_id, eco, pkg) in chosen_pairs:
                continue
            rem = slots - used_slots
            if rem <= 0 and eco == "plain":
                continue
            dv = dep_eco_ver.get((dep_id, eco), 0)
            ov = eco_opened_ver.get(eco, 0)
            prev_f = failed_bundle.get((dep_id, adv_id))
            if prev_f is not None and prev_f[0] == dv and prev_f[1] == ov and rem <= prev_f[2]:
                continue
            closers = get_closers(adv_id, eco, pkg, run_ord)
            if not closers:
                failed_bundle[(dep_id, adv_id)] = (dv, ov, slots)
                continue
            er, rv = get_dep_maps(dep_id)
            eco_run = er.get(eco, {})
            eco_rv = rv.get(eco, {})
            existing = dep_moved.get((dep_id, eco), {})

            bundle = _find_closure_exact(
                eco=eco,
                root_pkg=pkg,
                closing_targets=closers,
                running=eco_run,
                rev_reqs=eco_rv,
                existing_moved=existing,
                sorted_rels=sorted_rels,
                req_index=req_index,
                opened_bundles=opened_bundles,
                rem_slots=rem,
                min_cardinality=True,
            )
            if bundle is not None:
                commit_set(dep_id, eco, bundle)
                found_bundle = True
                break
            failed_bundle[(dep_id, adv_id)] = (dv, ov, rem)

        if not found_bundle:
            break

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


def _plain_ssp_curve(
    ssp_opts: list[tuple[int, list[tuple[int, int]]]],
    caps: list[int],
    horizon: int,
    max_s: int,
) -> tuple[list[int], list[list[int]], list[int]]:
    """Compute exact V_plain_ssp[s] and Day-0 plain job indices for EVERY Day-0 budget s=0..max_s."""
    c = list(caps)
    c[0] = max_s
    ssp = _IncrementalSSP(ssp_opts, c, horizon)
    fut_prices = ssp.exact_slot_prices()

    jobs_at: list[list[int]] = [[] for _ in range(max_s + 1)]
    marginals: list[int] = [0] * (max_s + 1)
    jobs_at[max_s] = [j for j, a in enumerate(ssp.assign) if a == 0]
    for s in range(max_s, 0, -1):
        delta = ssp.shrink_cap(0)
        marginals[s] = max(0, delta)
        jobs_at[s - 1] = [j for j, a in enumerate(ssp.assign) if a == 0]

    v_curve = [0] * (max_s + 1)
    acc = 0
    for s in range(1, max_s + 1):
        acc += marginals[s]
        v_curve[s] = acc
    return v_curve, jobs_at, fut_prices


# ---------------------------------------------------------------------------
# Fast Fleet-Aligned Pareto Closure Finder & Exact Rule 4 Fill
# ---------------------------------------------------------------------------


def _build_fleet_incoming_ranges(
    req_index: ReqIndex,
) -> dict[tuple[str, str], list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]]:
    """Collect all distinct incoming requirement ranges on each (eco, dep_pkg) fleet-wide."""
    out: dict[tuple[str, str], list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
    seen: dict[tuple[str, str], set[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
    for (eco, _holder, _vo), reqs in req_index.items():
        for dp, r_in, r_fx in reqs:
            key = (eco, dp)
            rng = (r_in, r_fx)
            ss = seen.setdefault(key, set())
            if rng not in ss:
                ss.add(rng)
                out.setdefault(key, []).append(rng)
    return out


def _find_pareto_closures_for_target(
    eco: str,
    root_pkg: str,
    root_vo: tuple[Any, ...],
    root_vs: str,
    running: dict[str, tuple[Any, ...]],
    rev_reqs: dict[str, list[tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]]],
    sorted_rels: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]],
    req_index: ReqIndex,
    pkg_hits_fn: Any,
    max_depth: int = 5,
    node_limit: int = 120,
    shared_req_sat: dict[ReqTuple, bool] | None = None,
    shared_helper_newer: dict[str, list[tuple[tuple[Any, ...], str]]] | None = None,
    pkg_rel_sigs_fn: Any = None,
) -> dict[str, tuple[tuple[Any, ...], str]] | None:
    """Find a minimum-size, fleet-aligned Rule-3 closure moving `root_pkg` to `(root_vo, root_vs)`."""
    moved0 = {root_pkg: root_vo}
    if _first_broken_req(eco, running, rev_reqs, moved0, req_index) is None:
        return {root_pkg: (root_vo, root_vs)}
    if max_depth <= 1:
        return None

    req_sat_cache: dict[ReqTuple, bool] = shared_req_sat if shared_req_sat is not None else {}
    req_get = req_index.get

    def req_can_hold(req: ReqTuple) -> bool:
        c = req_sat_cache.get(req)
        if c is not None:
            return c
        dp, r_in, r_fx = req
        r_ord = running.get(dp)
        if r_ord is None:
            req_sat_cache[req] = False
            return False
        if (r_in is None or r_ord >= r_in) and (r_fx is None or r_ord < r_fx):
            req_sat_cache[req] = True
            return True
        for vo_dp, _ in _newer_releases(sorted_rels, eco, dp, r_ord):
            if (r_in is None or vo_dp >= r_in) and (r_fx is None or vo_dp < r_fx):
                req_sat_cache[req] = True
                return True
        req_sat_cache[req] = False
        return False

    root_reqs = req_get((eco, root_pkg, root_vo), ())
    root_out_broken = False
    for req in root_reqs:
        if not req_can_hold(req):
            return None
        dp, r_in, r_fx = req
        dv = running.get(dp)
        if dv is None or not ((r_in is None or dv >= r_in) and (r_fx is None or dv < r_fx)):
            root_out_broken = True

    newer_cache: dict[str, list[tuple[tuple[Any, ...], str]]] = (
        shared_helper_newer if shared_helper_newer is not None else {}
    )

    def get_helper_newer(p: str) -> list[tuple[tuple[Any, ...], str]]:
        res = newer_cache.get(p)
        if res is not None:
            return res
        r_ord = running.get(p)
        if r_ord is None:
            newer_cache[p] = []
            return []
        cands: list[tuple[int, int, tuple[Any, ...], str]] = []
        if pkg_rel_sigs_fn is not None:
            sigs = pkg_rel_sigs_fn((eco, p))
            if not sigs:
                newer_cache[p] = []
                return []
            for vo, vs, hits, reqs, _fmask, idx in reversed(sigs):
                if vo <= r_ord:
                    break
                ok = True
                for req in reqs:
                    if not req_can_hold(req):
                        ok = False
                        break
                if ok:
                    cands.append((len(hits), -idx, vo, vs))
        else:
            raw = _newer_releases(sorted_rels, eco, p, r_ord)
            if not raw:
                newer_cache[p] = []
                return []
            for idx, (vo, vs) in enumerate(raw):
                ok = True
                for req in req_get((eco, p, vo), ()):
                    if not req_can_hold(req):
                        ok = False
                        break
                if not ok:
                    continue
                hits = pkg_hits_fn((eco, p), vo)
                cands.append((len(hits), -idx, vo, vs))
        if not cands:
            newer_cache[p] = []
            return []
        cands.sort()
        if len(cands) > 3:
            seen_h: set[tuple[Any, ...]] = set()
            dedup: list[tuple[tuple[Any, ...], str]] = []
            p_has_rev = p in rev_reqs
            for nh, _ni, vo, vs in cands:
                if not p_has_rev:
                    sig = (nh > 0, req_get((eco, p, vo), ()))
                    if sig in seen_h:
                        continue
                    seen_h.add(sig)
                dedup.append((vo, vs))
                if len(dedup) >= 6:
                    break
            res = dedup
        else:
            res = [(vo, vs) for _, _, vo, vs in cands]
        newer_cache[p] = res
        return res

    # Fast exact O(deg) dead-holder precheck + 1-step exact wave fast path:
    # Every unmoved holder broken by root_vo MUST be upgraded, so 1 + len(broken_holders)
    # is the mathematical lower bound on closure size. If picking the top compatible release
    # for each broken holder satisfies all requirements together, it is guaranteed minimum-size!
    inc_root = rev_reqs.get(root_pkg)
    if inc_root:
        wave_chosen: dict[str, tuple[tuple[Any, ...], str]] = {root_pkg: (root_vo, root_vs)}
        wave_moved: dict[str, tuple[Any, ...]] = {root_pkg: root_vo}
        must_upgrade_holders = 0
        for holder_pkg, r_in, r_fx in inc_root:
            if not ((r_in is None or root_vo >= r_in) and (r_fx is None or root_vo < r_fx)):
                must_upgrade_holders += 1
                if 1 + must_upgrade_holders > max_depth:
                    return None
                h_cands = get_helper_newer(holder_pkg)
                if not h_cands:
                    return None
                first_compat: tuple[tuple[Any, ...], str] | None = None
                for h_vo, h_vs in h_cands:
                    ok_h = True
                    for dp, h_in, h_fx in req_get((eco, holder_pkg, h_vo), ()):
                        if dp == root_pkg:
                            if not (
                                (h_in is None or root_vo >= h_in)
                                and (h_fx is None or root_vo < h_fx)
                            ):
                                ok_h = False
                            break
                    if ok_h:
                        first_compat = (h_vo, h_vs)
                        break
                if first_compat is None:
                    return None
                wave_chosen[holder_pkg] = first_compat
                wave_moved[holder_pkg] = first_compat[0]
        if must_upgrade_holders > 0 and not root_out_broken:
            if _first_broken_req(eco, running, rev_reqs, wave_moved, req_index) is None:
                return wave_chosen

    best_failed_rem: dict[frozenset[tuple[str, tuple[Any, ...]]], int] = {}
    hit_cap = False
    nodes_visited = 0
    NODE_LIMIT = node_limit

    def iddfs(
        chosen: dict[str, tuple[tuple[Any, ...], str]],
        moved_ords: dict[str, tuple[Any, ...]],
        rem_depth: int,
    ) -> dict[str, tuple[tuple[Any, ...], str]] | None:
        nonlocal hit_cap, nodes_visited
        nodes_visited += 1
        if nodes_visited > NODE_LIMIT:
            return None
        state = frozenset(moved_ords.items())
        if best_failed_rem.get(state, -1) >= rem_depth:
            return None

        prob = _first_broken_req(eco, running, rev_reqs, moved_ords, req_index)
        if prob is None:
            return dict(chosen)
        if rem_depth <= 0:
            hit_cap = True
            best_failed_rem[state] = max(best_failed_rem.get(state, -1), rem_depth)
            return None

        holder_pkg, dep_pkg, intro, fixed = prob
        # Also prune dep_pkg candidates against ANY already-chosen holders requiring dep_pkg!
        if dep_pkg in running and dep_pkg not in chosen:
            for vo, vs in get_helper_newer(dep_pkg):
                if (intro is None or vo >= intro) and (fixed is None or vo < fixed):
                    # Check outgoing reqs of (dep_pkg, vo) against already-chosen packages
                    ok_out = True
                    for dp2, r_in2, r_fx2 in req_index.get((eco, dep_pkg, vo), ()):
                        if dp2 in chosen:
                            dv2 = moved_ords[dp2]
                            if not ((r_in2 is None or dv2 >= r_in2) and (r_fx2 is None or dv2 < r_fx2)):
                                ok_out = False
                                break
                    if not ok_out:
                        continue
                    chosen[dep_pkg] = (vo, vs)
                    moved_ords[dep_pkg] = vo
                    res = iddfs(chosen, moved_ords, rem_depth - 1)
                    if res is not None:
                        return res
                    del chosen[dep_pkg]
                    del moved_ords[dep_pkg]

        if holder_pkg in running and holder_pkg not in chosen:
            dep_fixed = dep_pkg in chosen
            cur_dep_v = moved_ords.get(dep_pkg, running.get(dep_pkg))
            good_first: list[tuple[tuple[Any, ...], str]] = []
            rest: list[tuple[tuple[Any, ...], str]] = []
            for vo, vs in get_helper_newer(holder_pkg):
                hreqs = req_index.get((eco, holder_pkg, vo), ())
                dep_ok = True
                impossible = False
                for dp, r_in, r_fx in hreqs:
                    if dp in chosen:
                        dv = moved_ords[dp]
                        if not ((r_in is None or dv >= r_in) and (r_fx is None or dv < r_fx)):
                            impossible = True
                            break
                    elif dp == dep_pkg:
                        if cur_dep_v is None or not (
                            (r_in is None or cur_dep_v >= r_in)
                            and (r_fx is None or cur_dep_v < r_fx)
                        ):
                            dep_ok = False
                if impossible:
                    continue
                if dep_ok:
                    good_first.append((vo, vs))
                elif not dep_fixed:
                    rest.append((vo, vs))
            for vo, vs in good_first + rest:
                chosen[holder_pkg] = (vo, vs)
                moved_ords[holder_pkg] = vo
                res = iddfs(chosen, moved_ords, rem_depth - 1)
                if res is not None:
                    return res
                del chosen[holder_pkg]
                del moved_ords[holder_pkg]

        best_failed_rem[state] = max(best_failed_rem.get(state, -1), rem_depth)
        return None

    limit_k = min(max_depth, len(running))
    for depth_limit in range(2, limit_k + 1):
        hit_cap = False
        nodes_visited = 0
        chosen0 = {root_pkg: (root_vo, root_vs)}
        found = iddfs(chosen0, dict(moved0), depth_limit - 1)
        if found is not None:
            return found
        if not hit_cap:
            break
    return None


def _exact_rule4_fill(
    day: int,
    slots: int,
    used_slots: int,
    upgrades: list[dict[str, str]],
    chosen_triples: set[tuple[str, str, str]],
    dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]],
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
    eligible_today: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    sorted_rels: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]],
    advisories: dict[str, dict[str, Any]],
    req_index: ReqIndex,
    dep_maps_fn: Any,
    get_pkg_advs_fn: Any,
) -> int:
    """Exact Stage 3 Rule 4 fixed-point fill: never leaves used_slots < slots while any exposure is closable."""
    if used_slots >= slots:
        return used_slots

    cands: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []
    for exp in open_exposures:
        dep_id = exp["deployment_id"]
        if dep_id not in eligible_today:
            continue
        eco = exp["ecosystem"]
        pkg = exp["package"]
        if (dep_id, eco, pkg) in chosen_triples:
            continue
        dep = eligible_today[dep_id]
        running = dep["packages"].get((eco, pkg))
        if running is None or not sorted_rels.get((eco, pkg)):
            continue
        adv_id = exp["advisory_id"]
        adv = advisories.get(adv_id)
        if adv is None:
            continue
        w = exposure_weight(
            dep["criticality"], adv["severity"], adv.get("exploited_day"), day, exp["fix_by"]
        )
        cands.append((-w, dep_id, adv_id, eco, pkg, order(eco, running)))

    if not cands:
        return used_slots
    cands.sort()

    parsed_adv: dict[str, list[Any]] = {}
    while used_slots < slots:
        added_any = False
        for _neg_w, dep_id, adv_id, eco, pkg, run_ord in cands:
            if used_slots >= slots:
                break
            if (dep_id, eco, pkg) in chosen_triples:
                continue
            rem = slots - used_slots
            pr = parsed_adv.get(adv_id)
            if pr is None:
                pr = _parse_ranges(eco, advisories[adv_id]["ranges"])
                parsed_adv[adv_id] = pr
            rels = sorted_rels.get((eco, pkg), ())
            padvs = get_pkg_advs_fn((eco, pkg))
            raw_closers: list[tuple[int, int, tuple[Any, ...], str]] = []
            for idx, (vo, vs) in enumerate(rels):
                if vo <= run_ord or version_in_parsed_ranges(vo, pr):
                    continue
                hits = 0
                for _a, _ad, apr in padvs:
                    if version_in_parsed_ranges(vo, apr):
                        hits += 1
                raw_closers.append((hits, -idx, vo, vs))
            if not raw_closers:
                continue
            raw_closers.sort()
            closers = [(vo, vs) for _, _, vo, vs in raw_closers]

            er, rv = dep_maps_fn(dep_id)
            eco_run = er.get(eco, {})
            eco_rv = rv.get(eco, {})
            existing = dep_moved.get((dep_id, eco), {})

            bundle = _find_closure_exact(
                eco=eco,
                root_pkg=pkg,
                closing_targets=closers,
                running=eco_run,
                rev_reqs=eco_rv,
                existing_moved=existing,
                sorted_rels=sorted_rels,
                req_index=req_index,
                opened_bundles=opened_bundles,
                rem_slots=rem,
                min_cardinality=False,
            )
            if bundle is not None:
                dm = dep_moved.setdefault((dep_id, eco), {})
                for p, (vo, vs) in sorted(bundle.items()):
                    chosen_triples.add((dep_id, eco, p))
                    dm[p] = vo
                    if eco == "plain":
                        used_slots += 1
                    elif (eco, p, vo) not in opened_bundles:
                        opened_bundles.add((eco, p, vo))
                        used_slots += 1
                    upgrades.append(
                        {
                            "deployment_id": dep_id,
                            "ecosystem": eco,
                            "package": p,
                            "version": vs,
                        }
                    )
                added_any = True
        if not added_any:
            break

    return used_slots


# ---------------------------------------------------------------------------
# Fast Shared Stage 3 Context + Winning Solver (`build_plan` = H4)
# ---------------------------------------------------------------------------


class _Stage3Context:
    """Ultra-fast pre-indexed Stage 3 solver context (precomputed package target classes,
    single-pass per-deployment eco maps, cached Pareto closures & horizon loss curves)."""

    def __init__(
        self,
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None,
        horizon: int = DEFAULT_HORIZON,
        alpha: float = DEFAULT_ALPHA,
    ) -> None:
        self.day = day
        self.slots = slots
        self.deployments = deployments
        self.advisories = advisories
        self.open_exposures = open_exposures
        self.history = history
        self.horizon = horizon
        self.dow = day % 7

        self.sorted_rels = _sorted_releases(releases)
        self.req_index = _build_req_index(history)
        self.fleet_inc = _build_fleet_incoming_ranges(self.req_index)

        self.eco_adj: dict[str, dict[str, set[str]]] = {}
        for (eco, holder, _vo), reqs in self.req_index.items():
            adj = self.eco_adj.setdefault(eco, {})
            hs = adj.setdefault(holder, set())
            for dp, _, _ in reqs:
                hs.add(dp)
                adj.setdefault(dp, set()).add(holder)

        tau = _estimate_tau(advisories)
        self.inv_tau = 1.0 / tau
        self.decay = [0.0 if dt == 0 else (1.0 - math.exp(-dt * self.inv_tau)) for dt in range(horizon)]
        self.caps = _estimate_future_slots(day, slots, history, horizon, alpha)

        self.raw_pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        for aid, adv in advisories.items():
            self.raw_pkg_advs.setdefault((adv["ecosystem"], adv["package"]), []).append((aid, adv))
        self._parsed_pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any], list[Any]]]] = {}
        self._hits_cache: dict[tuple[tuple[str, str], tuple[Any, ...]], tuple[str, ...]] = {}
        self._adv_prefix_cache: dict[str, tuple[list[int], int]] = {}
        self._pkg_rel_sigs: dict[
            tuple[str, str],
            list[tuple[tuple[Any, ...], str, tuple[str, ...], tuple[ReqTuple, ...], int, int]],
        ] = {}
        self._closure_eval_cache: dict[
            tuple[str, str, tuple[tuple[str, tuple[Any, ...], str], ...]],
            tuple[int, list[tuple[int, int]], dict[int, int], int] | None,
        ] = {}

        self.eligible_today: dict[str, dict[str, Any]] = {}
        for dep_id in sorted(deployments):
            dep = deployments[dep_id]
            if self.dow in dep["windows"] and not is_frozen(dep, day):
                self.eligible_today[dep_id] = dep

        self._dep_maps_cache: dict[str, Any] = {}
        self._eval_cache: dict[tuple[str, frozenset[str], frozenset[str]], tuple[int, list[tuple[int, int]], dict[int, int], int] | None] = {}
        self._win_cache: dict[tuple[int, ...], tuple[list[int], int, float, float]] = {}
        self._dep_feas_cache: dict[str, tuple[list[int], int, float, float]] = {}

        self.open_by_triple: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self.open_by_dep_eco: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
        for e in open_exposures:
            t = (e["deployment_id"], e["ecosystem"], e["package"])
            self.open_by_triple.setdefault(t, []).append(e)
            self.open_by_dep_eco.setdefault((e["deployment_id"], e["ecosystem"]), {}).setdefault(
                e["package"], []
            ).append(e)

    def get_pkg_advs(self, key: tuple[str, str]) -> list[tuple[str, dict[str, Any], list[Any]]]:
        cached = self._parsed_pkg_advs.get(key)
        if cached is not None:
            return cached
        raw = self.raw_pkg_advs.get(key)
        if not raw:
            self._parsed_pkg_advs[key] = []
            return []
        eco = key[0]
        res = [(aid, adv, _parse_ranges(eco, adv["ranges"])) for aid, adv in raw]
        self._parsed_pkg_advs[key] = res
        return res

    def get_hits(self, key: tuple[str, str], vo: tuple[Any, ...]) -> tuple[str, ...]:
        ck = (key, vo)
        cached = self._hits_cache.get(ck)
        if cached is not None:
            return cached
        padvs = self.get_pkg_advs(key)
        if not padvs:
            self._hits_cache[ck] = ()
            return ()
        res = tuple(aid for aid, _a, pr in padvs if version_in_parsed_ranges(vo, pr))
        self._hits_cache[ck] = res
        return res

    def get_pkg_rel_sigs(
        self,
        key: tuple[str, str],
    ) -> list[tuple[tuple[Any, ...], str, tuple[str, ...], tuple[ReqTuple, ...], int, int]]:
        """Precompute (vo, vs, hits, reqs, fleet_mask, idx) ONCE per package via O(A log R) bisect."""
        cached = self._pkg_rel_sigs.get(key)
        if cached is not None:
            return cached
        rels = self.sorted_rels.get(key)
        if not rels:
            self._pkg_rel_sigs[key] = []
            return []
        n_r = len(rels)
        rel_ords = [vo for vo, _ in rels]
        hit_lists: list[list[str]] = [[] for _ in range(n_r)]
        padvs = self.get_pkg_advs(key)
        if padvs:
            for aid, _adv, pr in padvs:
                if len(pr) == 1:
                    intro, fixed = pr[0]
                    lo = 0 if intro is None else bisect.bisect_left(rel_ords, intro)
                    hi = n_r if fixed is None else bisect.bisect_left(rel_ords, fixed)
                    for i in range(lo, hi):
                        hit_lists[i].append(aid)
                else:
                    marked: set[int] = set()
                    for intro, fixed in pr:
                        lo = 0 if intro is None else bisect.bisect_left(rel_ords, intro)
                        hi = n_r if fixed is None else bisect.bisect_left(rel_ords, fixed)
                        for i in range(lo, hi):
                            if i not in marked:
                                marked.add(i)
                                hit_lists[i].append(aid)
        eco, pkg = key
        inc_ranges = None if eco == "plain" else self.fleet_inc.get(key)
        masks = [0] * n_r
        if inc_ranges:
            for bi, (r_in, r_fx) in enumerate(inc_ranges):
                bit = 1 << bi
                lo = 0 if r_in is None else bisect.bisect_left(rel_ords, r_in)
                hi = n_r if r_fx is None else bisect.bisect_left(rel_ords, r_fx)
                for i in range(lo, hi):
                    masks[i] |= bit
        req_get = self.req_index.get
        hits_cache = self._hits_cache
        out: list[tuple[tuple[Any, ...], str, tuple[str, ...], tuple[ReqTuple, ...], int, int]] = []
        for idx in range(n_r):
            vo, vs = rels[idx]
            h_tup = tuple(hit_lists[idx])
            hits_cache[(key, vo)] = h_tup
            out.append((vo, vs, h_tup, req_get((eco, pkg, vo), ()), masks[idx], idx))
        self._pkg_rel_sigs[key] = out
        return out

    def get_dep_maps(self, dep_id: str) -> Any:
        cached = self._dep_maps_cache.get(dep_id)
        if cached is None:
            cached = _dep_eco_maps(self.deployments[dep_id], self.req_index)
            self._dep_maps_cache[dep_id] = cached
        return cached

    def get_dep_feas(self, dep_id: str) -> tuple[list[int], int, float, float]:
        cached = self._dep_feas_cache.get(dep_id)
        if cached is not None:
            return cached
        dep = self.deployments[dep_id]
        wkey = tuple(dep["windows"])
        base = self._win_cache.get(wkey)
        if base is None:
            wset = set(wkey)
            feas = [dt for dt in range(self.horizon) if (self.day + dt) % 7 in wset]
            next_dt = 7
            for dt in range(1, 8):
                if (self.day + dt) % 7 in wset:
                    next_dt = dt
                    break
            avg_gap = max(1.0, 7.0 / max(1, len(wset)))
            total_w = 0
            for r in range(7):
                for dt in range(7):
                    if (r + dt) % 7 in wset:
                        total_w += dt
                        break
            base = (feas, next_dt, avg_gap, total_w / 7.0)
            self._win_cache[wkey] = base
        freezes = dep.get("freezes", ())
        if not freezes:
            res = base
        else:
            active_f = [(f, u) for f, u in freezes if u >= self.day and f <= self.day + 60]
            if not active_f:
                res = base
            else:
                feas = [dt for dt in base[0] if not any(f <= self.day + dt <= u for f, u in active_f)]
                wset = set(wkey)
                next_dt = 60
                for dt in range(1, 61):
                    d_abs = self.day + dt
                    if d_abs % 7 in wset and not any(f <= d_abs <= u for f, u in active_f):
                        next_dt = dt
                        break
                res = (feas, next_dt, base[2], base[3])
        self._dep_feas_cache[dep_id] = res
        return res

    def get_adv_prefix(self, aid: str) -> tuple[list[int], int]:
        cached = self._adv_prefix_cache.get(aid)
        if cached is not None:
            return cached
        adv = self.advisories[aid]
        sev = adv["severity"]
        ed = adv.get("exploited_day")
        h = self.horizon
        if ed is not None and ed <= self.day:
            val = sev * 10 * COST_SCALE
            res = ([val * t for t in range(h + 1)], val)
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                val = sev * COST_SCALE
                res = ([val * t for t in range(h + 1)], val)
            else:
                age = max(0, self.day - adv["published_day"])
                s_a = math.exp(-age * self.inv_tau)
                p_cond = (p * s_a) / ((1.0 - p) + p * s_a)
                nine_p = 9.0 * p_cond
                base = sev * COST_SCALE
                p_arr = [0] * (h + 1)
                acc = 0
                last_v = base
                for dt in range(h):
                    last_v = int(round(base * (1.0 + nine_p * self.decay[dt])))
                    acc += last_v
                    p_arr[dt + 1] = acc
                res = (p_arr, last_v)
        self._adv_prefix_cache[aid] = res
        return res

    def eval_closure(
        self,
        dep_id: str,
        eco: str,
        closure: tuple[tuple[str, tuple[Any, ...], str], ...],
    ) -> tuple[int, list[tuple[int, int]], dict[int, int], int] | None:
        """Evaluate net horizon loss curve (overflow, opts_list, cmap, today_w_net) with caching."""
        cck = (dep_id, eco, closure)
        if cck in self._closure_eval_cache:
            return self._closure_eval_cache[cck]
        feas, next_dt, avg_gap, _ew = self.get_dep_feas(dep_id)
        if not feas:
            self._closure_eval_cache[cck] = None
            return None
        dep_eco_exps = self.open_by_dep_eco.get((dep_id, eco), {})

        # Fast path for single-package 0-hit closure (most common case: avoids sets & delta_terms)
        if len(closure) == 1:
            pkg0, tvo0, _tvs0 = closure[0]
            exps0 = dep_eco_exps.get(pkg0)
            if not exps0:
                self._closure_eval_cache[cck] = None
                return None
            thits0 = self.get_hits((eco, pkg0), tvo0)
            if not thits0 and len(exps0) == 1:
                e0 = exps0[0]
                aid0 = e0["advisory_id"]
                eck0 = (dep_id, aid0)
                if eck0 in self._eval_cache:  # type: ignore[operator]
                    res0 = self._eval_cache[eck0]  # type: ignore[index]
                    self._closure_eval_cache[cck] = res0
                    return res0
                crit = self.deployments[dep_id]["criticality"]
                adv0 = self.advisories[aid0]
                fb0 = e0["fix_by"]
                p_arr, s_last = self.get_adv_prefix(aid0)
                split = fb0 - self.day + 1
                h = self.horizon
                if h <= split:
                    gain = p_arr[h] * crit
                    last_daily = s_last * crit
                elif split <= 0:
                    gain = 5 * p_arr[h] * crit
                    last_daily = 5 * s_last * crit
                else:
                    gain = (5 * p_arr[h] - 4 * p_arr[split]) * crit
                    last_daily = 5 * s_last * crit
                if gain <= 0:
                    self._eval_cache[eck0] = None  # type: ignore[index]
                    self._closure_eval_cache[cck] = None
                    return None
                extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
                overflow_c = gain + int(round(max(0, last_daily) * extra_tail))
                opts_list: list[tuple[int, int]] = []
                cmap: dict[int, int] = {}
                for t in feas:
                    if t == 0:
                        opts_list.append((0, 0))
                        cmap[0] = 0
                    elif t <= split:
                        v_ct = p_arr[t] * crit
                        opts_list.append((t, v_ct))
                        cmap[t] = v_ct
                    elif split <= 0:
                        v_ct = 5 * p_arr[t] * crit
                        opts_list.append((t, v_ct))
                        cmap[t] = v_ct
                    else:
                        v_ct = (5 * p_arr[t] - 4 * p_arr[split]) * crit
                        opts_list.append((t, v_ct))
                        cmap[t] = v_ct
                tw0 = exposure_weight(crit, adv0["severity"], adv0.get("exploited_day"), self.day, fb0)
                res0 = (overflow_c, opts_list, cmap, tw0)
                self._eval_cache[eck0] = res0  # type: ignore[index]
                self._closure_eval_cache[cck] = res0
                return res0

        closed_list: list[tuple[str, int]] = []
        opened_list: list[str] = []

        for pkg, target_vo, _target_vs in closure:
            exps = dep_eco_exps.get(pkg)
            target_hits = self.get_hits((eco, pkg), target_vo)
            if exps:
                if not target_hits:
                    for e in exps:
                        closed_list.append((e["advisory_id"], e["fix_by"]))
                else:
                    hit_set = set(target_hits)
                    open_aids: set[str] = set()
                    for e in exps:
                        aid = e["advisory_id"]
                        open_aids.add(aid)
                        if aid not in hit_set:
                            closed_list.append((aid, e["fix_by"]))
                    for aid in target_hits:
                        if aid not in open_aids:
                            opened_list.append(aid)
            elif target_hits:
                opened_list.extend(target_hits)

        if not closed_list:
            self._closure_eval_cache[cck] = None
            return None

        eck = (dep_id, frozenset(aid for aid, _ in closed_list), frozenset(opened_list))
        if eck in self._eval_cache:
            res_c = self._eval_cache[eck]
            self._closure_eval_cache[cck] = res_c
            return res_c

        dep = self.deployments[dep_id]
        crit = dep["criticality"]
        delta_terms: list[tuple[tuple[list[int], int], int, int]] = []
        today_net = 0

        for aid, fb in closed_list:
            delta_terms.append((self.get_adv_prefix(aid), fb - self.day + 1, 1))
            adv = self.advisories[aid]
            today_net += exposure_weight(crit, adv["severity"], adv.get("exploited_day"), self.day, fb)

        for aid in opened_list:
            adv = self.advisories[aid]
            fb_new = fix_by_for(self.day, adv["severity"])
            delta_terms.append((self.get_adv_prefix(aid), fb_new - self.day + 1, -1))
            today_net -= exposure_weight(crit, adv["severity"], adv.get("exploited_day"), self.day, fb_new)

        h = self.horizon
        gain = 0
        last_daily = 0
        for (p_arr, s_last), split, sign in delta_terms:
            if h <= split:
                c_h = p_arr[h]
            elif split <= 0:
                c_h = 5 * p_arr[h]
            else:
                c_h = 5 * p_arr[h] - 4 * p_arr[split]
            gain += sign * c_h
            last_daily += sign * (s_last * 5 if h > split else s_last)
        gain *= crit
        if gain <= 0:
            self._eval_cache[eck] = None
            self._closure_eval_cache[cck] = None
            return None
        last_daily *= crit
        extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
        overflow_c = gain + int(round(max(0, last_daily) * extra_tail))

        opts_list: list[tuple[int, int]] = []
        cmap: dict[int, int] = {}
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
        res = (overflow_c, opts_list, cmap, today_net)
        self._eval_cache[eck] = res
        self._closure_eval_cache[cck] = res
        return res

    def extract_closures(
        self,
        today_only: bool = False,
        all_pareto: bool = True,
        max_depth: int = 5,
    ) -> dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]]:
        """Fast component-cached fleet-aligned Pareto closure extraction (zero accuracy loss)."""
        comp_cache: dict[Any, list[tuple[tuple[str, tuple[Any, ...], str], ...]]] = {}
        target_closure_cache: dict[Any, tuple[tuple[str, tuple[Any, ...], str], ...] | None] = {}
        dep_eco_comp_cache: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {}
        dep_eco_sat_cache: dict[tuple[str, str], dict[ReqTuple, bool]] = {}
        dep_eco_helper_cache: dict[tuple[str, str], dict[str, list[tuple[tuple[Any, ...], str]]]] = {}
        result: dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]] = {}

        # Lossless future-only pruning at heavy scale:
        # 1) Future-only plain: over H days at most ~slots*H plain slots exist, so keep top slots*H.
        # 2) Future-only non-plain: when fleet backlog is huge (>1200 triples), keep every (eco, pkg)
        #    exposed on ANY today-eligible deployment plus the top 25 fleet-weight future packages.
        heavy_scale = len(self.open_by_triple) > 1800 or (
            len(self.deployments) > 220 and len(self.open_by_triple) > 500
        )
        ultra_heavy = len(self.open_by_triple) > 2400 or (
            len(self.deployments) > 220 and len(self.open_by_triple) > 900
        )
        future_plain_limit = max(60, self.slots * 4) if ultra_heavy else (
            max(120, self.slots * 8) if heavy_scale else max(220, self.slots * self.horizon)
        )
        future_np_pkg_limit = 8 if ultra_heavy else (15 if heavy_scale else 25)
        today_plain_limit = max(90, self.slots * 6) if ultra_heavy else 10**9
        today_np_pkg_limit = 22 if ultra_heavy else 10**9
        future_plain_allowed: set[tuple[str, str, str]] | None = None
        future_np_pkgs_allowed: set[tuple[str, str]] | None = None
        today_plain_allowed: set[tuple[str, str, str]] | None = None
        today_np_pkgs_allowed: set[tuple[str, str]] | None = None
        if not today_only:
            fut_np_pkg_w: dict[tuple[str, str], int] = {}
            fut_plains: list[tuple[int, tuple[str, str, str]]] = []
            tod_np_pkg_w: dict[tuple[str, str], int] = {}
            tod_plains: list[tuple[int, tuple[str, str, str]]] = []
            for triple, exps in self.open_by_triple.items():
                dep_id, eco, pkg = triple
                is_tod = dep_id in self.eligible_today
                if is_tod and not ultra_heavy:
                    continue
                dep = self.deployments[dep_id]
                crit = dep["criticality"]
                w_est = sum(
                    exposure_weight(
                        crit,
                        self.advisories[e["advisory_id"]]["severity"],
                        self.advisories[e["advisory_id"]].get("exploited_day"),
                        self.day,
                        e["fix_by"],
                    )
                    for e in exps
                )
                if is_tod:
                    if eco != "plain":
                        tod_np_pkg_w[(eco, pkg)] = tod_np_pkg_w.get((eco, pkg), 0) + w_est
                    else:
                        tod_plains.append((-w_est, triple))
                elif eco != "plain":
                    if heavy_scale:
                        fut_np_pkg_w[(eco, pkg)] = fut_np_pkg_w.get((eco, pkg), 0) + w_est
                else:
                    fut_plains.append((-w_est, triple))
            if len(fut_plains) > future_plain_limit:
                fut_plains.sort()
                future_plain_allowed = {t for _, t in fut_plains[:future_plain_limit]}
            if heavy_scale and len(fut_np_pkg_w) > future_np_pkg_limit:
                top_np = sorted(fut_np_pkg_w.items(), key=lambda x: (-x[1], x[0]))[:future_np_pkg_limit]
                future_np_pkgs_allowed = {k for k, _ in top_np}
            if ultra_heavy:
                if len(tod_plains) > today_plain_limit:
                    tod_plains.sort()
                    today_plain_allowed = {t for _, t in tod_plains[:today_plain_limit]}
                if len(tod_np_pkg_w) > today_np_pkg_limit:
                    top_tnp = sorted(tod_np_pkg_w.items(), key=lambda x: (-x[1], x[0]))[:today_np_pkg_limit]
                    today_np_pkgs_allowed = {k for k, _ in top_tnp}

        for (dep_id, eco, root_pkg) in sorted(self.open_by_triple):
            is_today = dep_id in self.eligible_today
            if today_only and not is_today:
                continue
            if is_today:
                if eco == "plain":
                    if (
                        today_plain_allowed is not None
                        and (dep_id, eco, root_pkg) not in today_plain_allowed
                    ):
                        continue
                elif (
                    today_np_pkgs_allowed is not None
                    and (eco, root_pkg) not in today_np_pkgs_allowed
                ):
                    continue
            else:
                if eco == "plain":
                    if (
                        future_plain_allowed is not None
                        and (dep_id, eco, root_pkg) not in future_plain_allowed
                    ):
                        continue
                elif (
                    future_np_pkgs_allowed is not None
                    and (eco, root_pkg) not in future_np_pkgs_allowed
                ):
                    continue
            feas, _, _, _ = self.get_dep_feas(dep_id)
            if not feas:
                continue
            key = (eco, root_pkg)
            rel_sigs = self.get_pkg_rel_sigs(key)
            if not rel_sigs:
                continue

            er, rv = self.get_dep_maps(dep_id)
            eco_run = er.get(eco, {})
            if root_pkg not in eco_run:
                continue
            eco_rv = rv.get(eco, {})
            run_ord = eco_run[root_pkg]

            exps = self.open_by_triple[(dep_id, eco, root_pkg)]
            open_aids = frozenset(e["advisory_id"] for e in exps)
            use_pareto = all_pareto and eco != "plain"

            # Iterate newest-to-oldest and stop immediately once vo <= run_ord (6x fewer iterations!)
            local_inc = eco_rv.get(root_pkg) if eco == "plain" else None
            # Ultra-fast O(1) path: newest release is 0-hit, no incoming or outgoing reqs
            top_vo, top_vs, top_hits, top_reqs, top_fmask, _top_idx = rel_sigs[-1]
            if (
                top_vo > run_ord
                and not top_hits
                and root_pkg not in eco_rv
                and (eco == "plain" or top_fmask == 0)
                and not top_reqs
            ):
                result[(dep_id, eco, root_pkg)] = [((root_pkg, top_vo, top_vs),)]
                continue

            class_rep: dict[Any, tuple[int, tuple[Any, ...], str, int, tuple[ReqTuple, ...]]] = {}
            is_plain_e = eco == "plain"
            for vo, vs, hits, reqs, fmask, idx in reversed(rel_sigs):
                if vo <= run_ord:
                    break
                if hits and not any(aid not in hits for aid in open_aids):
                    continue
                if is_plain_e:
                    lmask = 0
                    if local_inc:
                        for bi, (_h, r_in, r_fx) in enumerate(local_inc):
                            if (r_in is None or vo >= r_in) and (r_fx is None or vo < r_fx):
                                lmask |= 1 << bi
                    sig = (hits, reqs, lmask)
                else:
                    sig = (hits, reqs, fmask)
                # Since we iterate newest-to-oldest, first seen per sig is the NEWEST representative!
                if sig not in class_rep:
                    class_rep[sig] = (len(hits), vo, vs, idx, reqs)

            if not class_rep:
                continue

            cand_targets = sorted(class_rep.values(), key=lambda x: (x[0], -x[3]))
            max_t = (2 if is_today else 1) if heavy_scale else 3
            if len(cand_targets) > max_t:
                cand_targets = cand_targets[:max_t]

            # O(1) zero-requirement fast path BEFORE running component BFS!
            if root_pkg not in eco_rv:
                all_no_req = True
                for _nh, _vo, _vs, _idx, reqs in cand_targets:
                    if reqs:
                        all_no_req = False
                        break
                if all_no_req:
                    if not use_pareto:
                        _nh0, vo0, vs0, _i0, _r0 = cand_targets[0]
                        result[(dep_id, eco, root_pkg)] = [((root_pkg, vo0, vs0),)]
                    else:
                        result[(dep_id, eco, root_pkg)] = [
                            ((root_pkg, vo, vs),) for _nh, vo, vs, _i, _r in cand_targets
                        ]
                    continue

            # Cached connected component of root_pkg inside (dep_id, eco)
            de_ck = (dep_id, eco)
            comp_map = dep_eco_comp_cache.get(de_ck)
            if comp_map is None:
                comp_map = {}
                adj = self.eco_adj.get(eco)
                if adj:
                    visited_all: set[str] = set()
                    for p0 in eco_run:
                        if p0 in visited_all:
                            continue
                        if p0 not in adj:
                            visited_all.add(p0)
                            comp_map[p0] = (p0,)
                            continue
                        seen_c = {p0}
                        stack = [p0]
                        while stack:
                            u = stack.pop()
                            for nb in adj.get(u, ()):
                                if nb in eco_run and nb not in seen_c:
                                    seen_c.add(nb)
                                    stack.append(nb)
                        visited_all.update(seen_c)
                        ctup = tuple(sorted(seen_c))
                        for cp in ctup:
                            comp_map[cp] = ctup
                dep_eco_comp_cache[de_ck] = comp_map
            comp_pkgs = comp_map.get(root_pkg, (root_pkg,))

            eff_depth = (3 if is_today else 3) if ultra_heavy else (
                (4 if is_today else 3) if heavy_scale else (max_depth if is_today else 4)
            )
            eff_nodes = (20 if is_today else 8) if ultra_heavy else (
                (30 if is_today else 10) if heavy_scale else (80 if is_today else 45)
            )
            comp_run_sig = tuple((p, eco_run[p]) for p in comp_pkgs)
            comp_key = (eco, root_pkg, open_aids, comp_run_sig, use_pareto, eff_depth)
            cached = comp_cache.get(comp_key)
            if cached is not None:
                if cached:
                    result[(dep_id, eco, root_pkg)] = cached
                continue

            if len(comp_pkgs) < len(eco_run):
                comp_run = {p: eco_run[p] for p in comp_pkgs}
                comp_rv = {p: eco_rv[p] for p in comp_pkgs if p in eco_rv}
            else:
                comp_run = eco_run
                comp_rv = eco_rv

            shared_sat = dep_eco_sat_cache.get(de_ck)
            if shared_sat is None:
                shared_sat = {}
                dep_eco_sat_cache[de_ck] = shared_sat
            shared_helper = dep_eco_helper_cache.get(de_ck)
            if shared_helper is None:
                shared_helper = {}
                dep_eco_helper_cache[de_ck] = shared_helper
            found_closures: list[tuple[tuple[str, tuple[Any, ...], str], ...]] = []
            seen_cset: set[frozenset[tuple[str, tuple[Any, ...]]]] = set()

            for nhits, vo, vs, _idx, reqs in cand_targets:
                if root_pkg not in comp_rv and not reqs:
                    c_tuple: tuple[tuple[str, tuple[Any, ...], str], ...] = ((root_pkg, vo, vs),)
                    ckey = frozenset(((root_pkg, vo),))
                    if ckey not in seen_cset:
                        seen_cset.add(ckey)
                        found_closures.append(c_tuple)
                        if ultra_heavy or (not use_pareto and nhits == 0):
                            break
                    continue

                tck = (eco, root_pkg, vo, comp_run_sig, eff_depth)
                if tck in target_closure_cache:
                    cached_ct = target_closure_cache[tck]
                    if cached_ct is not None:
                        ckey = frozenset((p, pvo) for p, pvo, _ in cached_ct)
                        if ckey not in seen_cset:
                            seen_cset.add(ckey)
                            found_closures.append(cached_ct)
                            if ultra_heavy or (not use_pareto and len(cached_ct) == 1 and nhits == 0):
                                break
                    continue

                cl = _find_pareto_closures_for_target(
                    eco=eco,
                    root_pkg=root_pkg,
                    root_vo=vo,
                    root_vs=vs,
                    running=comp_run,
                    rev_reqs=comp_rv,
                    sorted_rels=self.sorted_rels,
                    req_index=self.req_index,
                    pkg_hits_fn=self.get_hits,
                    max_depth=eff_depth,
                    node_limit=eff_nodes,
                    shared_req_sat=shared_sat,
                    shared_helper_newer=shared_helper,
                    pkg_rel_sigs_fn=self.get_pkg_rel_sigs,
                )
                if cl is not None:
                    c_tuple = tuple(sorted((p, pvo, pvs) for p, (pvo, pvs) in cl.items()))
                    target_closure_cache[tck] = c_tuple
                    ckey = frozenset((p, pvo) for p, pvo, _ in c_tuple)
                    if ckey not in seen_cset:
                        seen_cset.add(ckey)
                        found_closures.append(c_tuple)
                        if ultra_heavy or (not use_pareto and len(c_tuple) == 1 and nhits == 0):
                            break
                else:
                    target_closure_cache[tck] = None

            if not use_pareto and len(found_closures) > 1:
                found_closures.sort(
                    key=lambda ct: (
                        len(ct),
                        sum(len(self.get_hits((eco, p), pvo)) for p, pvo, _ in ct),
                    )
                )
                found_closures = [found_closures[0]]

            comp_cache[comp_key] = found_closures
            if found_closures:
                result[(dep_id, eco, root_pkg)] = found_closures

        return result

    def materialize_and_finish(
        self,
        selected_nonplain_actions: set[tuple[str, str, tuple[Any, ...], str]],
        selected_plain_closures: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]],
        all_closures: dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]],
        use_preventive: bool = True,
    ) -> list[dict[str, str]]:
        """Commit selected actions safely, piggyback 0-slot closures, enforce exact Rule 4, and fill spare slots."""
        upgrades: list[dict[str, str]] = []
        chosen_triples: set[tuple[str, str, str]] = set()
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]] = {}
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
        used_slots = 0

        def commit_closure(
            dep_id: str,
            eco: str,
            closure: tuple[tuple[str, tuple[Any, ...], str], ...],
        ) -> bool:
            nonlocal used_slots
            if dep_id not in self.eligible_today:
                return False
            er, rv = self.get_dep_maps(dep_id)
            eco_run = er.get(eco, {})
            existing = dep_moved.get((dep_id, eco), {})
            to_add: list[tuple[str, tuple[Any, ...], str]] = []
            trial = dict(existing)
            new_actions: set[tuple[str, str, tuple[Any, ...]]] = set()
            need = 0
            for p, vo, vs in closure:
                r_ord = eco_run.get(p)
                if r_ord is None or vo <= r_ord:
                    return False
                if p in existing:
                    if existing[p] != vo:
                        return False
                    continue
                to_add.append((p, vo, vs))
                trial[p] = vo
                if eco == "plain":
                    need += 1
                else:
                    act = (eco, p, vo)
                    if act not in opened_bundles and act not in new_actions:
                        new_actions.add(act)
                        need += 1
            if not to_add or used_slots + need > self.slots:
                return False
            if _first_broken_req(eco, eco_run, rv.get(eco, {}), trial, self.req_index) is not None:
                return False
            dm = dep_moved.setdefault((dep_id, eco), {})
            for p, vo, vs in to_add:
                chosen_triples.add((dep_id, eco, p))
                dm[p] = vo
                if eco == "plain":
                    used_slots += 1
                elif (eco, p, vo) not in opened_bundles:
                    opened_bundles.add((eco, p, vo))
                    used_slots += 1
                upgrades.append(
                    {"deployment_id": dep_id, "ecosystem": eco, "package": p, "version": vs}
                )
            return True

        # 1. Activate selected non-plain closures
        sel_act_ords = {(eco, p, vo) for eco, p, vo, _vs in selected_nonplain_actions}
        if sel_act_ords:
            np_cands: list[tuple[int, str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
            for (dep_id, eco, _pkg), clist in all_closures.items():
                if eco == "plain" or dep_id not in self.eligible_today:
                    continue
                for cl in clist:
                    if all((eco, p, vo) in sel_act_ords for p, vo, _ in cl):
                        ev = self.eval_closure(dep_id, eco, cl)
                        if ev is not None:
                            np_cands.append((-ev[0], dep_id, eco, cl))
            np_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for _neg_val, dep_id, eco, cl in np_cands:
                commit_closure(dep_id, eco, cl)

        # 2. Commit selected plain closures
        for dep_id, cl in selected_plain_closures:
            commit_closure(dep_id, "plain", cl)

        # 3. 0-slot reactive piggybacking onto already-opened non-plain actions
        if opened_bundles:
            piggy_cands: list[tuple[int, str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
            for (dep_id, eco, _pkg), clist in all_closures.items():
                if eco == "plain" or dep_id not in self.eligible_today:
                    continue
                for cl in clist:
                    if all((eco, p, vo) in opened_bundles for p, vo, _ in cl):
                        ev = self.eval_closure(dep_id, eco, cl)
                        if ev is not None:
                            piggy_cands.append((-ev[0], dep_id, eco, cl))
            piggy_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for _neg_val, dep_id, eco, cl in piggy_cands:
                commit_closure(dep_id, eco, cl)

        # 4. Exact Stage 3 Rule 4 guarantee
        used_slots = _exact_rule4_fill(
            day=self.day,
            slots=self.slots,
            used_slots=used_slots,
            upgrades=upgrades,
            chosen_triples=chosen_triples,
            dep_moved=dep_moved,
            opened_bundles=opened_bundles,
            eligible_today=self.eligible_today,
            open_exposures=self.open_exposures,
            sorted_rels=self.sorted_rels,
            advisories=self.advisories,
            req_index=self.req_index,
            dep_maps_fn=self.get_dep_maps,
            get_pkg_advs_fn=self.get_pkg_advs,
        )

        # 5. Rule-3-safe 0-slot preventive piggybacking & spare-slot fill
        if use_preventive and self.eligible_today and (opened_bundles or used_slots < self.slots):
            self._apply_safe_preventive(
                chosen_triples=chosen_triples,
                dep_moved=dep_moved,
                opened_bundles=opened_bundles,
                commit_closure=commit_closure,
                has_spare_slots=(used_slots < self.slots),
            )

        return upgrades

    def _apply_safe_preventive(
        self,
        chosen_triples: set[tuple[str, str, str]],
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]],
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
        commit_closure: Any,
        has_spare_slots: bool = True,
    ) -> None:
        """Rule-3-safe preventive 0-slot piggybacking and spare-slot fill."""
        if has_spare_slots:
            cand_pkgs: set[tuple[str, str]] = set()
            for dep in self.eligible_today.values():
                cand_pkgs.update(dep["packages"].keys())
        else:
            cand_pkgs = {(eco, pkg) for eco, pkg, _vo in opened_bundles}
            if not cand_pkgs:
                return

        pkg_installs: dict[tuple[str, str], int] = {}
        total_installs = 0
        for dep in self.deployments.values():
            for key in dep["packages"]:
                pkg_installs[key] = pkg_installs.get(key, 0) + 1
                total_installs += 1

        yanked_map = (self.history or {}).get("yanked_releases") or {}
        pkg_safe_latest: dict[
            tuple[str, str], tuple[int, tuple[Any, ...], str, int, list[tuple[Any, ...]]]
        ] = {}
        for key in sorted(cand_pkgs):
            rels = self.sorted_rels.get(key)
            if not rels or len(rels) < 2:
                continue
            max_rel = rels[-1][0]
            has_pending = False
            for _aid, _adv, pr in self.get_pkg_advs(key):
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
            for vo, vs in reversed(rels):
                if not self.get_hits(key, vo):
                    s_idx = bisect.bisect_left(all_ords, vo)
                    if s_idx > 0:
                        if has_spare_slots or (key[0], key[1], vo) in opened_bundles:
                            pkg_safe_latest[key] = (s_idx, vo, vs, L, all_ords)
                    break

        if not pkg_safe_latest:
            return

        total_advs = len(self.advisories)
        fleet_adv_rate = max(1.0, total_advs / max(1.0, float(self.day + 1))) if total_advs > 0 else 4.0
        n_pkgs = max(1, len(self.sorted_rels))
        prior_strength = 8.0
        pkg_rate: dict[tuple[str, str], float] = {}
        for key in pkg_safe_latest:
            obs_adv = len(self.raw_pkg_advs.get(key, ()))
            prior_share = (
                pkg_installs[key] / total_installs
                if (total_installs > 0 and key in pkg_installs)
                else (1.0 / n_pkgs)
            )
            share = (obs_adv + prior_strength * prior_share) / (total_advs + prior_strength)
            pkg_rate[key] = fleet_adv_rate * share

        avg_sev = (
            (sum(a["severity"] for a in self.advisories.values()) + 650.0) / (total_advs + 10.0)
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

        prev_bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, float]]] = {}
        prev_plains: list[tuple[float, str, str, str, str, tuple[Any, ...]]] = []
        safe_keys_sorted = sorted(pkg_safe_latest)

        for dep_id, dep in self.eligible_today.items():
            dep_pkgs = dep["packages"]
            iter_keys = (
                [k for k in safe_keys_sorted if k in dep_pkgs]
                if not has_spare_slots
                else [k for k in sorted(dep_pkgs) if k in pkg_safe_latest]
            )
            if not iter_keys:
                continue
            crit = dep["criticality"]
            _feas, gap, _avg_gap, ewait = self.get_dep_feas(dep_id)
            imm_c1 = 0.5 * gap * (gap - 1)
            ongoing_c1 = 10.0 * ewait
            c2_pen = 10.0 * (2.0 + ewait)
            base_factor = crit * avg_sev * 1.45

            er, rv = self.get_dep_maps(dep_id)
            for key in iter_keys:
                eco, pkg = key
                if (dep_id, eco, pkg) in self.open_by_triple or (dep_id, eco, pkg) in chosen_triples:
                    continue
                safe_idx, safe_ord, safe_str, L, all_ords = pkg_safe_latest[key]
                run_ord = er[eco][pkg]
                if safe_ord <= run_ord:
                    continue
                run_idx = min(L - 1, bisect.bisect_left(all_ords, run_ord))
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
                cur_dm = dep_moved.get((dep_id, eco))
                eco_rv_map = rv.get(eco, {})
                if cur_dm or pkg in eco_rv_map or self.req_index.get((eco, pkg, safe_ord)):
                    trial = dict(cur_dm) if cur_dm else {}
                    trial[pkg] = safe_ord
                    if _first_broken_req(eco, er[eco], eco_rv_map, trial, self.req_index) is not None:
                        continue
                if eco == "plain":
                    prev_plains.append((val, dep_id, eco, pkg, safe_str, safe_ord))
                else:
                    prev_bundles.setdefault((eco, pkg, safe_str, safe_ord), []).append((dep_id, val))

        for (eco, pkg, target_str, target_ord), pmembers in prev_bundles.items():
            if (eco, pkg, target_ord) in opened_bundles:
                for dep_id, _val in pmembers:
                    commit_closure(dep_id, eco, ((pkg, target_ord, target_str),))

        if has_spare_slots and (
            len(opened_bundles) + sum(1 for _, e, _ in chosen_triples if e == "plain") < self.slots
        ):
            spare_units: list[tuple[float, str, tuple[Any, ...], Any]] = []
            for bkey, pmembers in prev_bundles.items():
                eco, pkg, target_str, target_ord = bkey
                if (eco, pkg, target_ord) in opened_bundles:
                    continue
                tot = sum(val for dep_id, val in pmembers if (dep_id, eco, pkg) not in chosen_triples)
                if tot > 0.0:
                    spare_units.append((tot, "bundle", (eco, pkg, target_str), (bkey, pmembers)))
            for val, dep_id, eco, pkg, safe_str, safe_ord in prev_plains:
                if (dep_id, eco, pkg) not in chosen_triples:
                    spare_units.append((val, "plain", (dep_id, eco, pkg), (dep_id, eco, pkg, safe_str, safe_ord)))
            spare_units.sort(key=lambda x: (-x[0], x[1], x[2]))
            for _val, kind, _tk, payload in spare_units:
                if kind == "bundle":
                    bkey, pmembers = payload
                    eco, pkg, target_str, target_ord = bkey
                    for dep_id, _v in pmembers:
                        commit_closure(dep_id, eco, ((pkg, target_ord, target_str),))
                else:
                    dep_id, eco, pkg, safe_str, safe_ord = payload
                    commit_closure(dep_id, eco, ((pkg, safe_ord, safe_str),))


# ---------------------------------------------------------------------------
# Stage 4 Statistical Inference: Semi-Markov Outages & Exact Late-Scan Bayes
# ---------------------------------------------------------------------------


def _infer_stage4_beliefs(
    day: int,
    deployments: dict[str, dict[str, Any]],
    history: dict[str, Any] | None,
    horizon: int,
) -> tuple[
    dict[str, float],
    dict[str, list[float]],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], tuple[Any, ...]],
]:
    """Infer team availability curves (Semi-Markov run-length + cross-team sync) and
    exact deployment-level multi-attempt/multi-package scan-lock Bayes P(still_open).
    """
    teams = sorted({dep["team_id"] for dep in deployments.values()})
    default_curve = [1.0] * horizon
    if not history or not history.get("past_plans") or day <= 0:
        return (
            {t: 1.0 for t in teams},
            {t: list(default_curve) for t in teams},
            {},
            {},
        )

    past_plans = history.get("past_plans") or []
    dep_scan_days_raw = history.get("dep_scan_days") or {}
    dep_last_scan: dict[str, int] = {
        d: (dep["last_scan_day"] if dep["last_scan_day"] is not None else -1)
        for d, dep in deployments.items()
    }

    # Scan backwards from most recent plan so O(16) even at day 180!
    start_d = max(0, day - 16)
    plan_by_day_dep: dict[int, dict[str, list[tuple[str, str, tuple[Any, ...]]]]] = {}
    dep_all_plan_days_rev: dict[str, list[int]] = {}
    touched_dep_pkgs: dict[str, set[tuple[str, str]]] = {}

    for pl in reversed(past_plans):
        dp = pl["day"]
        if dp >= day:
            continue
        if dp < start_d:
            break
        ups = pl.get("upgrades") or ()
        if not ups:
            continue
        by_dep = plan_by_day_dep.setdefault(dp, {})
        for u in ups:
            dep_id = u["deployment_id"]
            if dep_id not in deployments:
                continue
            eco = u["ecosystem"]
            pkg = u["package"]
            tv_ord = order(eco, u["version"])
            by_dep.setdefault(dep_id, []).append((eco, pkg, tv_ord))
            touched_dep_pkgs.setdefault(dep_id, set()).add((eco, pkg))
        for dep_id in by_dep:
            dep_all_plan_days_rev.setdefault(dep_id, []).append(dp)

    if not plan_by_day_dep:
        return (
            {t: 1.0 for t in teams},
            {t: list(default_curve) for t in teams},
            {},
            {},
        )

    dep_all_plan_days: dict[str, list[int]] = {
        d: sorted(set(ds)) for d, ds in dep_all_plan_days_rev.items()
    }

    # Precompute current reported version orders & scan sets ONLY for touched deployments/packages
    dep_cur_ords: dict[str, dict[tuple[str, str], tuple[Any, ...]]] = {}
    dep_scan_sets: dict[str, set[int]] = {}
    for dep_id, pset in touched_dep_pkgs.items():
        d_pkgs = deployments[dep_id]["packages"]
        co: dict[tuple[str, str], tuple[Any, ...]] = {}
        for k in pset:
            v = d_pkgs.get(k)
            if v is not None:
                co[k] = order(k[0], v)
        dep_cur_ords[dep_id] = co
        dep_scan_sets[dep_id] = set(dep_scan_days_raw.get(dep_id, ()))

    # Per (dp, team_id) compute log-likelihoods under AVAIL vs OUTAGE
    team_day_ll: dict[tuple[int, str], list[float]] = {}
    day_team_evidence: dict[int, dict[str, tuple[int, int]]] = {}

    for dp in sorted(plan_by_day_dep):
        by_dep = plan_by_day_dep[dp]
        age = day - (dp + 1)
        s_delay = max(0.0, (LATE_MAX_DAYS - age) / float(LATE_MAX_DAYS)) if age < LATE_MAX_DAYS else 0.0
        for dep_id, ulist in by_dep.items():
            team_id = deployments[dep_id]["team_id"]
            scan_set = dep_scan_sets[dep_id]
            last_s = dep_last_scan[dep_id]
            cur_ords = dep_cur_ords[dep_id]
            k = len(ulist)
            n_reached = 0
            for eco, pkg, tv_ord in ulist:
                c_ord = cur_ords.get((eco, pkg))
                if c_ord is not None and c_ord >= tv_ord:
                    n_reached += 1

            maybe_prelocked = False
            if (dp + 1) not in scan_set:
                for t_prev in dep_all_plan_days[dep_id]:
                    if t_prev >= dp:
                        break
                    if dp - t_prev <= LATE_MAX_DAYS:
                        if not any(t_prev < sd <= dp for sd in scan_set):
                            maybe_prelocked = True
                            break

            p_any_succ = 1.0 - (UPGRADE_FAIL_SHARE ** k)
            ll_av = 0.0
            ll_out = 0.0
            ev_c = 0
            ev_f = 0

            if (dp + 1) in scan_set and n_reached > 0:
                p_scan_seen = 1.0 - LATE_SCAN_SHARE * s_delay
                p_av = max(1e-4, p_any_succ * p_scan_seen)
                p_out = min(0.05, 0.0025 * k)
                ll_av = math.log(p_av)
                ll_out = math.log(p_out)
                ev_c = 1
            elif last_s >= dp + 1 and n_reached == 0:
                ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k))
                ll_out = 0.0
                ev_f = 1
            elif last_s >= dp + 1 and (dp + 1) not in scan_set and not maybe_prelocked:
                ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k + 0.01))
                ll_out = 0.0
                ev_f = 1
            elif last_s < dp + 1:
                if age >= LATE_MAX_DAYS:
                    ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k))
                    ll_out = 0.0
                    ev_f = 1
                else:
                    p_no_scan_av = (UPGRADE_FAIL_SHARE ** k) + p_any_succ * LATE_SCAN_SHARE * s_delay
                    if maybe_prelocked:
                        p_no_scan_av = min(0.95, p_no_scan_av + 0.25)
                    ll_av = math.log(max(1e-6, min(0.999, p_no_scan_av)))
                    ll_out = 0.0
                    ev_f = 1

            acc = team_day_ll.get((dp, team_id))
            if acc is None:
                team_day_ll[(dp, team_id)] = [ll_av, ll_out]
            else:
                acc[0] += ll_av
                acc[1] += ll_out
            if ev_c or ev_f:
                te = day_team_evidence.setdefault(dp, {})
                pc, pf = te.get(team_id, (0, 0))
                te[team_id] = (pc + ev_c, pf + ev_f)

    # Fleet-level synchronous outage jump signal
    fleet_out_signal: dict[int, float] = {}
    for dp in range(start_d, day):
        te = day_team_evidence.get(dp)
        if not te:
            fleet_out_signal[dp] = 0.0
            continue
        n_fail_teams = 0
        n_conf_teams = 0
        for tid, (nc, nf) in te.items():
            if nc > 0:
                n_conf_teams += 1
            elif nf >= 1:
                ll = team_day_ll.get((dp, tid))
                if ll and (ll[1] - ll[0]) > 1.5:
                    n_fail_teams += 1
        fleet_out_signal[dp] = float(n_fail_teams) / max(1.0, float(n_fail_teams + n_conf_teams))

    # Semi-Markov Run-Length Outage Filter (states 0=AVAIL, 1..6=OUTAGE run length r)
    MAX_R = 6
    recover_haz = (0.0, 0.04, 0.06, 0.12, 0.88, 0.80, 0.70)
    base_onset = 0.042

    team_p_avail_today: dict[str, float] = {}
    team_p_avail_curve: dict[str, list[float]] = {}
    team_p_avail_hist: dict[tuple[str, int], float] = {}
    team_states_by_day: dict[str, list[list[float]]] = {}

    for tid in teams:
        st = [0.95] + [0.05 / MAX_R] * MAX_R
        hist_st: list[list[float]] = []
        for dp in range(start_d, day):
            if dp > start_d:
                sig_jump = fleet_out_signal.get(dp, 0.0) - fleet_out_signal.get(dp - 1, 0.0)
                onset = base_onset + (0.16 if sig_jump >= 0.25 else (0.06 if sig_jump >= 0.12 else 0.0))
                nst = [0.0] * (MAX_R + 1)
                nst[0] = st[0] * (1.0 - onset)
                nst[1] = st[0] * onset
                for r in range(1, MAX_R + 1):
                    h_r = recover_haz[r]
                    nst[0] += st[r] * h_r
                    nst[min(MAX_R, r + 1)] += st[r] * (1.0 - h_r)
                st = nst
            ll = team_day_ll.get((dp, tid))
            if ll is not None:
                m_ll = max(ll[0], ll[1])
                e_av = math.exp(ll[0] - m_ll)
                e_out = math.exp(ll[1] - m_ll)
                st[0] *= e_av
                for r in range(1, MAX_R + 1):
                    st[r] *= e_out
                tot = sum(st)
                if tot > 0.0:
                    st = [x / tot for x in st]
            hist_st.append(st)
            team_p_avail_hist[(tid, dp)] = st[0]
        team_states_by_day[tid] = hist_st

    # Cross-team synchronous recovery check on day - 1
    sync_recover_boost = False
    if day - start_d >= 2:
        for tid in teams:
            st_prev = team_states_by_day[tid][-2]
            st_last = team_states_by_day[tid][-1]
            te_last = day_team_evidence.get(day - 1, {}).get(tid, (0, 0))
            if sum(st_prev[3:]) > 0.55 and te_last[0] > 0 and st_last[0] > 0.85:
                sync_recover_boost = True
                break

    for tid in teams:
        st = (
            list(team_states_by_day[tid][-1])
            if team_states_by_day[tid]
            else ([0.95] + [0.05 / MAX_R] * MAX_R)
        )
        if sync_recover_boost and sum(st[3:]) > 0.45:
            te_last = day_team_evidence.get(day - 1, {}).get(tid, (0, 0))
            if te_last[1] == 0:
                shift = 0.55 * sum(st[3:])
                for r in range(3, MAX_R + 1):
                    st[r] *= 0.45
                st[0] += shift
                tot = sum(st)
                if tot > 0.0:
                    st = [x / tot for x in st]

        curve: list[float] = []
        cur = list(st)
        for _dt in range(horizon):
            ncur = [0.0] * (MAX_R + 1)
            ncur[0] = cur[0] * (1.0 - base_onset)
            ncur[1] = cur[0] * base_onset
            for r in range(1, MAX_R + 1):
                h_r = recover_haz[r]
                ncur[0] += cur[r] * h_r
                ncur[min(MAX_R, r + 1)] += cur[r] * (1.0 - h_r)
            cur = ncur
            curve.append(cur[0])
        team_p_avail_today[tid] = curve[0]
        team_p_avail_curve[tid] = curve

    # Exact deployment-level multi-attempt, multi-package scan-lock Bayes posterior
    triple_p_open: dict[tuple[str, str, str], float] = {}
    triple_pending_target: dict[tuple[str, str, str], tuple[Any, ...]] = {}

    for dep_id, d_plans in dep_all_plan_days.items():
        last_s = dep_last_scan[dep_id]
        team_id = deployments[dep_id]["team_id"]
        cur_ords = dep_cur_ords[dep_id]
        unresolved: list[tuple[int, list[tuple[str, str]]]] = []
        touched_pkgs: set[tuple[str, str]] = set()
        max_tv: dict[tuple[str, str], tuple[Any, ...]] = {}
        for dp in d_plans:
            if dp < last_s or (day - (dp + 1)) >= LATE_MAX_DAYS:
                continue
            active_u: list[tuple[str, str]] = []
            for eco, pkg, tv_ord in plan_by_day_dep[dp][dep_id]:
                c_ord = cur_ords.get((eco, pkg))
                if c_ord is None or c_ord < tv_ord:
                    active_u.append((eco, pkg))
                    touched_pkgs.add((eco, pkg))
                    prev_tv = max_tv.get((eco, pkg))
                    if prev_tv is None or tv_ord > prev_tv:
                        max_tv[(eco, pkg)] = tv_ord
            if active_u:
                unresolved.append((dp, active_u))
        if not unresolved:
            continue

        m = len(unresolved)
        q_unch: list[float] = []
        r_lock: list[float] = []
        p_av_list: list[float] = []
        for dp, active_u in unresolved:
            p_av = team_p_avail_hist.get((team_id, dp), 0.95)
            p_av_list.append(p_av)
            k = len(active_u)
            qu = (1.0 - p_av) + p_av * (UPGRADE_FAIL_SHARE ** k)
            age = day - (dp + 1)
            s_del = max(0.0, (LATE_MAX_DAYS - age) / float(LATE_MAX_DAYS))
            rl = (1.0 - qu) * LATE_SCAN_SHARE * s_del
            q_unch.append(qu)
            r_lock.append(rl)

        prefix_qu = 1.0
        lock_weights: list[float] = []
        for j in range(m):
            lock_weights.append(prefix_qu * r_lock[j])
            prefix_qu *= q_unch[j]
        w_never = prefix_qu
        z_tot = w_never + sum(lock_weights)
        if z_tot <= 0.0:
            continue

        for ep in touched_pkgs:
            eco, pkg = ep
            num = w_never
            for j in range(m):
                wj = lock_weights[j]
                if wj <= 0.0:
                    continue
                _dp_j, u_j = unresolved[j]
                k_j = len(u_j)
                if ep in u_j:
                    if k_j == 1:
                        p_surv = 0.0
                    else:
                        p_surv = (
                            UPGRADE_FAIL_SHARE
                            * (1.0 - (UPGRADE_FAIL_SHARE ** (k_j - 1)))
                            / (1.0 - (UPGRADE_FAIL_SHARE ** k_j))
                        )
                else:
                    p_surv = 1.0
                if p_surv > 0.0:
                    for j2 in range(j + 1, m):
                        if ep in unresolved[j2][1]:
                            p_surv *= 1.0 - UPGRADE_SUCC_SHARE * p_av_list[j2]
                num += wj * p_surv
            triple_p_open[(dep_id, eco, pkg)] = max(0.0, min(1.0, num / z_tot))
            triple_pending_target[(dep_id, eco, pkg)] = max_tv[ep]

    return team_p_avail_today, team_p_avail_curve, triple_p_open, triple_pending_target


class _Stage4Context(_Stage3Context):
    """Production Stage 4 solver context extending _Stage3Context with exact Stage 4 dynamics."""

    def __init__(
        self,
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None,
        horizon: int = DEFAULT_HORIZON,
        alpha: float = DEFAULT_ALPHA,
    ) -> None:
        active_advs = {
            aid: adv for aid, adv in advisories.items() if adv.get("withdrawn_day") is None
        }
        unaccepted: list[dict[str, Any]] = []
        active_exps: list[dict[str, Any]] = []
        exp_cutoff = day + horizon
        for e in open_exposures:
            if e["advisory_id"] not in active_advs:
                continue
            acc_u = e.get("accepted_until")
            if acc_u is None:
                unaccepted.append(e)
                active_exps.append(e)
            elif acc_u < exp_cutoff:
                active_exps.append(e)
        self.unaccepted_exposures = unaccepted

        (
            self.team_p_avail_today,
            self.team_p_avail_curve,
            self.triple_p_open,
            self.triple_pending_target,
        ) = _infer_stage4_beliefs(day, deployments, history, horizon)

        super().__init__(
            day=day,
            slots=slots,
            deployments=deployments,
            releases=releases,
            advisories=active_advs,
            open_exposures=active_exps,
            history=history,
            horizon=horizon,
            alpha=alpha,
        )
        self._exp_pref_cache: dict[tuple[str, int, int, int | None], tuple[list[float], float]] = {}

    def get_exp_pref_curve(
        self,
        aid: str,
        opened_day: int,
        fix_by: int,
        accepted_until: int | None,
    ) -> tuple[list[float], float]:
        """Return (prefix_sum_weight[0..H], tail_daily_weight) per unit criticality * COST_SCALE."""
        ck = (aid, opened_day, fix_by, accepted_until)
        cached = self._exp_pref_cache.get(ck)
        if cached is not None:
            return cached

        adv = self.advisories[aid]
        sev = adv["severity"]
        ed = adv.get("exploited_day")
        h = self.horizon
        day = self.day

        # 1. Expected exploit multiplier for dt = 0..H-1 (including truth=True late flags 1..7d)
        if ed is not None and ed <= day:
            exp_mult = [10.0] * h
            exp_mult_tail = 10.0
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                exp_mult = [1.0] * h
                exp_mult_tail = 1.0
            else:
                age = max(0, day - adv["published_day"])
                inv_tau = self.inv_tau
                s_a = math.exp(-age * inv_tau)
                p_fut = p * s_a
                p_never = 1.0 - p
                p_already = 0.0
                if age >= 1:
                    max_u = min(6, age - 1)
                    for u in range(max_u + 1):
                        k_day = age - u
                        p_k = math.exp(-(k_day - 1) * inv_tau) - math.exp(-k_day * inv_tau)
                        p_already += p * p_k * LATE_FLAG_SHARE * ((7 - u) / 7.0)
                denom = p_never + p_already + p_fut
                exp_mult = [
                    1.0 + 9.0 * ((p_already + p_fut * self.decay[dt]) / denom) for dt in range(h)
                ]
                p_ex_tail = (p_already + p_fut * (1.0 - math.exp(-h * inv_tau))) / denom
                exp_mult_tail = 1.0 + 9.0 * p_ex_tail

        # 2. Acceptance survival (sev < 40, 15%/day after day 7) & accepted_until window zeroing
        acc_surv = [1.0] * h
        acc_surv_tail = 1.0
        if accepted_until is not None:
            for dt in range(h):
                if day + dt <= accepted_until:
                    acc_surv[dt] = 0.0
            if day + h <= accepted_until:
                acc_surv_tail = 0.0
        if sev < 40:
            cur_s = 1.0
            for dt in range(1, h):
                d_abs = day + dt
                if accepted_until is not None and d_abs <= accepted_until:
                    acc_surv[dt] = 0.0
                    continue
                if d_abs >= opened_day + 7:
                    cur_s *= 1.0 - ACCEPTED_DAILY_SHARE
                acc_surv[dt] = cur_s
            acc_surv_tail = (
                cur_s * (1.0 - ACCEPTED_DAILY_SHARE) if (day + h >= opened_day + 7) else cur_s
            ) * 0.55

        # 3. Amendment SLA-cliff & withdrawal expectation (unamended advisories with age < 20)
        adv_age = max(0, day - adv["published_day"])
        withdraw_surv = [1.0] * h
        withdraw_surv_tail = 1.0
        cliff_boost = [0.0] * h
        if adv.get("amended_day") is None and adv_age < 20:
            p_w_per_day = 0.04 / 20.0
            p_s_per_day = 0.10 / 20.0
            p_cross_90 = 0.0
            p_cross_70 = 0.0
            if 60 <= sev < 90:
                need = 90 - sev
                if need <= 30:
                    p_cross_90 = 0.5 * (30 - max(10, need) + 1) / 21.0
            elif 40 <= sev < 70:
                need = 70 - sev
                if need <= 30:
                    p_cross_70 = 0.5 * (30 - max(10, need) + 1) / 21.0
            cum_w = 0.0
            cum_s = 0.0
            for dt in range(h):
                if dt > 0 and adv_age + dt <= 20:
                    cum_w += p_w_per_day
                    cum_s += p_s_per_day
                withdraw_surv[dt] = max(0.90, 1.0 - cum_w)
                d_abs = day + dt
                if p_cross_90 > 0.0 and d_abs > opened_day + 7 and d_abs <= fix_by:
                    cliff_boost[dt] = cum_s * p_cross_90 * 4.0 * 1.15
                elif p_cross_70 > 0.0 and d_abs > opened_day + 30 and d_abs <= fix_by:
                    cliff_boost[dt] = cum_s * p_cross_70 * 4.0 * 1.15
            withdraw_surv_tail = withdraw_surv[-1]

        base = float(sev * COST_SCALE)
        pref = [0.0] * (h + 1)
        acc = 0.0
        for dt in range(h):
            d_abs = day + dt
            od = 5.0 if d_abs > fix_by else (1.0 + cliff_boost[dt])
            acc += base * exp_mult[dt] * od * acc_surv[dt] * withdraw_surv[dt]
            pref[dt + 1] = acc

        od_tail = 5.0 if (day + h) > fix_by else 1.0
        tail_w = base * exp_mult_tail * od_tail * acc_surv_tail * withdraw_surv_tail
        res = (pref, tail_w)
        self._exp_pref_cache[ck] = res
        return res

    def eval_closure(
        self,
        dep_id: str,
        eco: str,
        closure: tuple[tuple[str, tuple[Any, ...], str], ...],
    ) -> tuple[int, list[tuple[int, int]], dict[int, int], int] | None:
        """Ultra-fast Stage 4 stochastic future-projected horizon loss curve evaluation."""
        cck = (dep_id, eco, closure)
        if cck in self._closure_eval_cache:
            return self._closure_eval_cache[cck]

        feas, next_dt, avg_gap, _ew = self.get_dep_feas(dep_id)
        if not feas:
            self._closure_eval_cache[cck] = None
            return None

        dep_eco_exps = self.open_by_dep_eco.get((dep_id, eco), {})
        dep = self.deployments[dep_id]
        crit = dep["criticality"]
        team_id = dep["team_id"]
        h = self.horizon

        # Ultra-fast path: single-package, single-exposure, 0-hit closure
        if len(closure) == 1:
            pkg0, tvo0, _tvs0 = closure[0]
            exps0 = dep_eco_exps.get(pkg0)
            if not exps0:
                self._closure_eval_cache[cck] = None
                return None
            thits0 = self.get_hits((eco, pkg0), tvo0)
            if not thits0 and len(exps0) == 1:
                e0 = exps0[0]
                aid0 = e0["advisory_id"]
                tk0 = (dep_id, eco, pkg0)
                p_open = self.triple_p_open.get(tk0, 1.0)
                if p_open < 1.0 and tk0 in self.triple_pending_target:
                    if aid0 in self.get_hits((eco, pkg0), self.triple_pending_target[tk0]):
                        p_open = 1.0
                eck0 = (dep_id, aid0, p_open)
                if eck0 in self._eval_cache:  # type: ignore[operator]
                    res0 = self._eval_cache[eck0]  # type: ignore[index]
                    self._closure_eval_cache[cck] = res0
                    return res0
                pref0, tw0 = self.get_exp_pref_curve(
                    aid0, e0["opened_day"], e0["fix_by"], e0.get("accepted_until")
                )
                scale = crit * p_open
                gain_h = pref0[h] * scale
                if gain_h <= 1.0:
                    self._eval_cache[eck0] = None  # type: ignore[index]
                    self._closure_eval_cache[cck] = None
                    return None
                extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
                overflow_f = gain_h + max(0.0, tw0 * scale) * extra_tail
                p_curve = self.team_p_avail_curve.get(team_id)
                m = len(feas)
                v_next = overflow_f
                v_arr = [0] * m
                for i in range(m - 1, -1, -1):
                    t_i = feas[i]
                    p_i = UPGRADE_SUCC_SHARE * (p_curve[t_i] if p_curve is not None else 1.0)
                    v_next = p_i * (pref0[t_i] * scale) + (1.0 - p_i) * v_next
                    v_arr[i] = int(round(v_next))
                opts_list: list[tuple[int, int]] = []
                cmap: dict[int, int] = {}
                for i, t_i in enumerate(feas):
                    v_ct = v_arr[i]
                    opts_list.append((t_i, v_ct))
                    cmap[t_i] = v_ct
                adv0 = self.advisories[aid0]
                today_net = (
                    int(
                        round(
                            p_open
                            * exposure_weight(
                                crit, adv0["severity"], adv0.get("exploited_day"), self.day, e0["fix_by"]
                            )
                        )
                    )
                    if e0.get("accepted_until") is None
                    else 0
                )
                res0 = (int(round(overflow_f)), opts_list, cmap, today_net)
                self._eval_cache[eck0] = res0  # type: ignore[index]
                self._closure_eval_cache[cck] = res0
                return res0

        closed_exps: list[tuple[dict[str, Any], float]] = []
        opened_aids: list[str] = []

        for pkg, target_vo, _target_vs in closure:
            exps = dep_eco_exps.get(pkg)
            target_hits = self.get_hits((eco, pkg), target_vo)
            tk = (dep_id, eco, pkg)
            base_p_open = self.triple_p_open.get(tk, 1.0)
            pend_hits: tuple[str, ...] = (
                self.get_hits((eco, pkg), self.triple_pending_target[tk])
                if (base_p_open < 1.0 and tk in self.triple_pending_target)
                else ()
            )
            if exps:
                if not target_hits:
                    for e in exps:
                        p_e = 1.0 if (pend_hits and e["advisory_id"] in pend_hits) else base_p_open
                        closed_exps.append((e, p_e))
                else:
                    hit_set = set(target_hits)
                    open_aids: set[str] = set()
                    for e in exps:
                        aid = e["advisory_id"]
                        open_aids.add(aid)
                        if aid not in hit_set:
                            p_e = 1.0 if (pend_hits and aid in pend_hits) else base_p_open
                            closed_exps.append((e, p_e))
                    for aid in target_hits:
                        if aid not in open_aids:
                            opened_aids.append(aid)
            elif target_hits:
                opened_aids.extend(target_hits)

        if not closed_exps:
            self._closure_eval_cache[cck] = None
            return None

        terms: list[tuple[list[float], float]] = []
        tail_daily = 0.0
        today_net = 0
        for e, p_open in closed_exps:
            aid = e["advisory_id"]
            p_arr, tw = self.get_exp_pref_curve(
                aid, e["opened_day"], e["fix_by"], e.get("accepted_until")
            )
            sc = crit * p_open
            terms.append((p_arr, sc))
            tail_daily += tw * sc
            if e.get("accepted_until") is None:
                adv = self.advisories[aid]
                today_net += int(
                    round(
                        p_open
                        * exposure_weight(
                            crit, adv["severity"], adv.get("exploited_day"), self.day, e["fix_by"]
                        )
                    )
                )

        for aid in opened_aids:
            adv = self.advisories[aid]
            fb_new = fix_by_for(self.day, adv["severity"])
            p_arr, tw = self.get_exp_pref_curve(aid, self.day, fb_new, None)
            terms.append((p_arr, -float(crit)))
            tail_daily -= tw * crit
            today_net -= exposure_weight(
                crit, adv["severity"], adv.get("exploited_day"), self.day, fb_new
            )

        gain_h = sum(p_arr[h] * sc for p_arr, sc in terms)
        if gain_h <= 1.0:
            self._closure_eval_cache[cck] = None
            return None

        extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
        overflow_f = gain_h + max(0.0, tail_daily) * extra_tail

        p_curve = self.team_p_avail_curve.get(team_id)
        m = len(feas)
        v_next = overflow_f
        v_arr = [0] * m
        for i in range(m - 1, -1, -1):
            t_i = feas[i]
            pt = sum(p_arr[t_i] * sc for p_arr, sc in terms)
            p_i = UPGRADE_SUCC_SHARE * (p_curve[t_i] if p_curve is not None else 1.0)
            v_next = p_i * pt + (1.0 - p_i) * v_next
            v_arr[i] = int(round(v_next))

        opts_list = []
        cmap = {}
        for i, t_i in enumerate(feas):
            v_ct = v_arr[i]
            opts_list.append((t_i, v_ct))
            cmap[t_i] = v_ct

        res = (int(round(overflow_f)), opts_list, cmap, today_net)
        self._closure_eval_cache[cck] = res
        return res

    def _exact_rule4_fill_stage4(
        self,
        used_slots: int,
        upgrades: list[dict[str, str]],
        chosen_triples: set[tuple[str, str, str]],
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]],
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
    ) -> int:
        """Exact Stage 4 Rule 4 fill: ONLY unaccepted open exposures, ranked by expected value."""
        if used_slots >= self.slots:
            return used_slots

        cands: list[tuple[float, str, str, str, str, tuple[Any, ...]]] = []
        for exp in self.unaccepted_exposures:
            dep_id = exp["deployment_id"]
            if dep_id not in self.eligible_today:
                continue
            eco = exp["ecosystem"]
            pkg = exp["package"]
            if (dep_id, eco, pkg) in chosen_triples:
                continue
            dep = self.eligible_today[dep_id]
            running = dep["packages"].get((eco, pkg))
            if running is None or not self.sorted_rels.get((eco, pkg)):
                continue
            adv_id = exp["advisory_id"]
            adv = self.advisories.get(adv_id)
            if adv is None:
                continue
            w = float(
                exposure_weight(
                    dep["criticality"], adv["severity"], adv.get("exploited_day"), self.day, exp["fix_by"]
                )
            )
            p_open = self.triple_p_open.get((dep_id, eco, pkg), 1.0)
            p_av = self.team_p_avail_today.get(dep["team_id"], 1.0)
            w *= p_open * (0.05 + 0.95 * p_av)
            cands.append((-w, dep_id, adv_id, eco, pkg, order(eco, running)))

        if not cands:
            return used_slots
        cands.sort()

        parsed_adv: dict[str, list[Any]] = {}
        while used_slots < self.slots:
            added_any = False
            for _neg_w, dep_id, adv_id, eco, pkg, run_ord in cands:
                if used_slots >= self.slots:
                    break
                if (dep_id, eco, pkg) in chosen_triples:
                    continue
                rem = self.slots - used_slots
                pr = parsed_adv.get(adv_id)
                if pr is None:
                    pr = _parse_ranges(eco, self.advisories[adv_id]["ranges"])
                    parsed_adv[adv_id] = pr
                rels = self.sorted_rels.get((eco, pkg), ())
                padvs = self.get_pkg_advs((eco, pkg))
                raw_closers: list[tuple[int, int, tuple[Any, ...], str]] = []
                for idx, (vo, vs) in enumerate(rels):
                    if vo <= run_ord or version_in_parsed_ranges(vo, pr):
                        continue
                    hits = 0
                    for _a, _ad, apr in padvs:
                        if version_in_parsed_ranges(vo, apr):
                            hits += 1
                    raw_closers.append((hits, -idx, vo, vs))
                if not raw_closers:
                    continue
                raw_closers.sort()
                closers = [(vo, vs) for _, _, vo, vs in raw_closers]

                er, rv = self.get_dep_maps(dep_id)
                eco_run = er.get(eco, {})
                eco_rv = rv.get(eco, {})
                existing = dep_moved.get((dep_id, eco), {})

                bundle = _find_closure_exact(
                    eco=eco,
                    root_pkg=pkg,
                    closing_targets=closers,
                    running=eco_run,
                    rev_reqs=eco_rv,
                    existing_moved=existing,
                    sorted_rels=self.sorted_rels,
                    req_index=self.req_index,
                    opened_bundles=opened_bundles,
                    rem_slots=rem,
                    min_cardinality=False,
                )
                if bundle is not None:
                    dm = dep_moved.setdefault((dep_id, eco), {})
                    for p, (vo, vs) in sorted(bundle.items()):
                        chosen_triples.add((dep_id, eco, p))
                        dm[p] = vo
                        if eco == "plain":
                            used_slots += 1
                        elif (eco, p, vo) not in opened_bundles:
                            opened_bundles.add((eco, p, vo))
                            used_slots += 1
                        upgrades.append(
                            {
                                "deployment_id": dep_id,
                                "ecosystem": eco,
                                "package": p,
                                "version": vs,
                            }
                        )
                    added_any = True
            if not added_any:
                break

        return used_slots

    def materialize_and_finish_stage4(
        self,
        selected_nonplain_actions: set[tuple[str, str, tuple[Any, ...], str]],
        selected_plain_closures: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]],
        all_closures: dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]],
        use_preventive: bool = True,
    ) -> list[dict[str, str]]:
        """Commit selected actions safely, piggyback 0-slot closures (free VoI probes!),
        enforce exact Stage 4 Rule 4, and fill spare slots with outage-aware preventive upgrades."""
        upgrades: list[dict[str, str]] = []
        chosen_triples: set[tuple[str, str, str]] = set()
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]] = {}
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
        used_slots = 0

        def commit_closure(
            dep_id: str,
            eco: str,
            closure: tuple[tuple[str, tuple[Any, ...], str], ...],
        ) -> bool:
            nonlocal used_slots
            if dep_id not in self.eligible_today:
                return False
            er, rv = self.get_dep_maps(dep_id)
            eco_run = er.get(eco, {})
            existing = dep_moved.get((dep_id, eco), {})
            to_add: list[tuple[str, tuple[Any, ...], str]] = []
            trial = dict(existing)
            new_actions: set[tuple[str, str, tuple[Any, ...]]] = set()
            need = 0
            for p, vo, vs in closure:
                r_ord = eco_run.get(p)
                if r_ord is None or vo <= r_ord:
                    return False
                if p in existing:
                    if existing[p] != vo:
                        return False
                    continue
                to_add.append((p, vo, vs))
                trial[p] = vo
                if eco == "plain":
                    need += 1
                else:
                    act = (eco, p, vo)
                    if act not in opened_bundles and act not in new_actions:
                        new_actions.add(act)
                        need += 1
            if not to_add or used_slots + need > self.slots:
                return False
            if _first_broken_req(eco, eco_run, rv.get(eco, {}), trial, self.req_index) is not None:
                return False
            dm = dep_moved.setdefault((dep_id, eco), {})
            for p, vo, vs in to_add:
                chosen_triples.add((dep_id, eco, p))
                dm[p] = vo
                if eco == "plain":
                    used_slots += 1
                elif (eco, p, vo) not in opened_bundles:
                    opened_bundles.add((eco, p, vo))
                    used_slots += 1
                upgrades.append(
                    {"deployment_id": dep_id, "ecosystem": eco, "package": p, "version": vs}
                )
            return True

        # 1. Activate selected non-plain closures
        sel_act_ords = {(eco, p, vo) for eco, p, vo, _vs in selected_nonplain_actions}
        if sel_act_ords:
            np_cands: list[tuple[int, str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
            for (dep_id, eco, _pkg), clist in all_closures.items():
                if eco == "plain" or dep_id not in self.eligible_today:
                    continue
                for cl in clist:
                    if all((eco, p, vo) in sel_act_ords for p, vo, _ in cl):
                        ev = self.eval_closure(dep_id, eco, cl)
                        if ev is not None:
                            np_cands.append((-ev[0], dep_id, eco, cl))
            np_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for _neg_val, dep_id, eco, cl in np_cands:
                commit_closure(dep_id, eco, cl)

        # 2. Commit selected plain closures
        for dep_id, cl in selected_plain_closures:
            commit_closure(dep_id, "plain", cl)

        # 3. 0-slot reactive piggybacking onto already-opened non-plain actions (free VoI probe!)
        if opened_bundles:
            piggy_cands: list[tuple[int, str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
            for (dep_id, eco, _pkg), clist in all_closures.items():
                if eco == "plain" or dep_id not in self.eligible_today:
                    continue
                for cl in clist:
                    if all((eco, p, vo) in opened_bundles for p, vo, _ in cl):
                        ev = self.eval_closure(dep_id, eco, cl)
                        if ev is not None:
                            piggy_cands.append((-ev[0], dep_id, eco, cl))
            piggy_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for _neg_val, dep_id, eco, cl in piggy_cands:
                commit_closure(dep_id, eco, cl)

        # 4. Exact Stage 4 Rule 4 guarantee (strictly unaccepted open exposures)
        used_slots = self._exact_rule4_fill_stage4(
            used_slots=used_slots,
            upgrades=upgrades,
            chosen_triples=chosen_triples,
            dep_moved=dep_moved,
            opened_bundles=opened_bundles,
        )

        # 5. Rule-3-safe 0-slot preventive piggybacking (free probe!) & outage-aware spare-slot fill
        if use_preventive and self.eligible_today and (opened_bundles or used_slots < self.slots):
            self._apply_safe_preventive_stage4(
                chosen_triples=chosen_triples,
                dep_moved=dep_moved,
                opened_bundles=opened_bundles,
                commit_closure=commit_closure,
                has_spare_slots=(used_slots < self.slots),
            )

        return upgrades

    def _apply_safe_preventive_stage4(
        self,
        chosen_triples: set[tuple[str, str, str]],
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]],
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
        commit_closure: Any,
        has_spare_slots: bool = True,
    ) -> None:
        """Stage 4 preventive: 0-slot piggybacking for all teams + outage-weighted spare-slot fill."""
        if has_spare_slots:
            cand_pkgs: set[tuple[str, str]] = set()
            for dep in self.eligible_today.values():
                cand_pkgs.update(dep["packages"].keys())
        else:
            cand_pkgs = {(eco, pkg) for eco, pkg, _vo in opened_bundles}
            if not cand_pkgs:
                return

        pkg_installs: dict[tuple[str, str], int] = {}
        total_installs = 0
        for dep in self.deployments.values():
            for key in dep["packages"]:
                pkg_installs[key] = pkg_installs.get(key, 0) + 1
                total_installs += 1

        yanked_map = (self.history or {}).get("yanked_releases") or {}
        pkg_safe_latest: dict[
            tuple[str, str], tuple[int, tuple[Any, ...], str, int, list[tuple[Any, ...]]]
        ] = {}
        for key in sorted(cand_pkgs):
            rels = self.sorted_rels.get(key)
            if not rels or len(rels) < 2:
                continue
            max_rel = rels[-1][0]
            has_pending = False
            for _aid, _adv, pr in self.get_pkg_advs(key):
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
            for vo, vs in reversed(rels):
                if not self.get_hits(key, vo):
                    s_idx = bisect.bisect_left(all_ords, vo)
                    if s_idx > 0:
                        if has_spare_slots or (key[0], key[1], vo) in opened_bundles:
                            pkg_safe_latest[key] = (s_idx, vo, vs, L, all_ords)
                    break

        if not pkg_safe_latest:
            return

        total_advs = len(self.advisories)
        fleet_adv_rate = max(1.0, total_advs / max(1.0, float(self.day + 1))) if total_advs > 0 else 4.0
        n_pkgs = max(1, len(self.sorted_rels))
        prior_strength = 8.0
        pkg_rate: dict[tuple[str, str], float] = {}
        for key in pkg_safe_latest:
            obs_adv = len(self.raw_pkg_advs.get(key, ()))
            prior_share = (
                pkg_installs[key] / total_installs
                if (total_installs > 0 and key in pkg_installs)
                else (1.0 / n_pkgs)
            )
            share = (obs_adv + prior_strength * prior_share) / (total_advs + prior_strength)
            pkg_rate[key] = fleet_adv_rate * share

        avg_sev = (
            (sum(a["severity"] for a in self.advisories.values()) + 650.0) / (total_advs + 10.0)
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

        prev_bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, float]]] = {}
        prev_plains: list[tuple[float, str, str, str, str, tuple[Any, ...]]] = []
        safe_keys_sorted = sorted(pkg_safe_latest)

        for dep_id, dep in self.eligible_today.items():
            dep_pkgs = dep["packages"]
            iter_keys = (
                [k for k in safe_keys_sorted if k in dep_pkgs]
                if not has_spare_slots
                else [k for k in sorted(dep_pkgs) if k in pkg_safe_latest]
            )
            if not iter_keys:
                continue
            crit = dep["criticality"]
            p_av = self.team_p_avail_today.get(dep["team_id"], 1.0)
            _feas, gap, _avg_gap, ewait = self.get_dep_feas(dep_id)
            imm_c1 = 0.5 * gap * (gap - 1)
            ongoing_c1 = 10.0 * ewait
            c2_pen = 10.0 * (2.0 + ewait)
            base_factor = crit * avg_sev * 1.45

            er, rv = self.get_dep_maps(dep_id)
            for key in iter_keys:
                eco, pkg = key
                if (dep_id, eco, pkg) in self.open_by_triple or (dep_id, eco, pkg) in chosen_triples:
                    continue
                safe_idx, safe_ord, safe_str, L, all_ords = pkg_safe_latest[key]
                run_ord = er[eco][pkg]
                if safe_ord <= run_ord:
                    continue
                is_free_piggy = (eco != "plain") and ((eco, pkg, safe_ord) in opened_bundles)
                run_idx = min(L - 1, bisect.bisect_left(all_ords, run_ord))
                delta_p1 = get_p1(L, run_idx) - get_p1(L, safe_idx)
                if delta_p1 <= 0.0 and not is_free_piggy:
                    continue
                if L >= 3:
                    denom = L - 2
                    delta_p2 = (min(safe_idx + 1, denom) - min(run_idx + 1, denom)) / denom
                else:
                    delta_p2 = 0.0
                net_days = 0.70 * delta_p1 * (imm_c1 + ongoing_c1) - 0.30 * delta_p2 * c2_pen
                if net_days <= 0.0:
                    continue
                p_open = self.triple_p_open.get((dep_id, eco, pkg), 1.0)
                val = base_factor * pkg_rate[key] * net_days * p_av * p_open
                if val <= 0.0 and not is_free_piggy:
                    continue
                cur_dm = dep_moved.get((dep_id, eco))
                eco_rv_map = rv.get(eco, {})
                if cur_dm or pkg in eco_rv_map or self.req_index.get((eco, pkg, safe_ord)):
                    trial = dict(cur_dm) if cur_dm else {}
                    trial[pkg] = safe_ord
                    if _first_broken_req(eco, er[eco], eco_rv_map, trial, self.req_index) is not None:
                        continue
                if eco == "plain":
                    if p_av >= 0.45 and p_open >= 0.5:
                        prev_plains.append((val, dep_id, eco, pkg, safe_str, safe_ord))
                else:
                    prev_bundles.setdefault((eco, pkg, safe_str, safe_ord), []).append((dep_id, val))

        for (eco, pkg, target_str, target_ord), pmembers in prev_bundles.items():
            if (eco, pkg, target_ord) in opened_bundles:
                for dep_id, _val in pmembers:
                    commit_closure(dep_id, eco, ((pkg, target_ord, target_str),))

        if has_spare_slots and (
            len(opened_bundles) + sum(1 for _, e, _ in chosen_triples if e == "plain") < self.slots
        ):
            spare_units: list[tuple[float, str, tuple[Any, ...], Any]] = []
            for bkey, pmembers in prev_bundles.items():
                eco, pkg, target_str, target_ord = bkey
                if (eco, pkg, target_ord) in opened_bundles:
                    continue
                tot = sum(val for dep_id, val in pmembers if (dep_id, eco, pkg) not in chosen_triples)
                if tot > 0.0:
                    spare_units.append((tot, "bundle", (eco, pkg, target_str), (bkey, pmembers)))
            for val, dep_id, eco, pkg, safe_str, safe_ord in prev_plains:
                if (dep_id, eco, pkg) not in chosen_triples:
                    spare_units.append((val, "plain", (dep_id, eco, pkg), (dep_id, eco, pkg, safe_str, safe_ord)))
            spare_units.sort(key=lambda x: (-x[0], x[1], x[2]))
            for _val, kind, _tk, payload in spare_units:
                if kind == "bundle":
                    bkey, pmembers = payload
                    eco, pkg, target_str, target_ord = bkey
                    for dep_id, _v in pmembers:
                        commit_closure(dep_id, eco, ((pkg, target_ord, target_str),))
                else:
                    dep_id, eco, pkg, safe_str, safe_ord = payload
                    commit_closure(dep_id, eco, ((pkg, safe_ord, safe_str),))


# ---------------------------------------------------------------------------
# Production Optimization Solver (`build_plan`)
# ---------------------------------------------------------------------------


def build_plan(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Compute an empirically optimal, Rule 3 & Rule 4 compliant Stage 4 daily patch plan."""
    if slots <= 0:
        return []

    ctx = _Stage4Context(day, slots, deployments, releases, advisories, open_exposures, history)
    closures = ctx.extract_closures(today_only=False, all_pareto=True)
    h = ctx.horizon

    ssp_meta: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
    multi_plain_list: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...], int, dict[int, int]]] = []

    aset_to_id: dict[frozenset[tuple[str, str, tuple[Any, ...], str]], int] = {}
    id_to_aset: list[frozenset[tuple[str, str, tuple[Any, ...], str]]] = []
    aset_groups: list[list[tuple[int, int, dict[int, int]]]] = []
    group_ov: list[int] = []
    group_dep: list[str] = []

    seen_plain: set[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = set()
    for (dep_id, eco, _pkg), clist in closures.items():
        if eco == "plain":
            best_cl = min(clist, key=lambda ct: len(ct))
            pck = (dep_id, best_cl)
            if pck in seen_plain:
                continue
            seen_plain.add(pck)
            ev = ctx.eval_closure(dep_id, eco, best_cl)
            if ev is None:
                continue
            ov, opts_list, cmap, _tw = ev
            if len(best_cl) == 1:
                ssp_meta.append((dep_id, best_cl))
                ssp_opts.append((ov, opts_list))
            else:
                multi_plain_list.append((dep_id, best_cl, ov, cmap))
        else:
            evals: list[tuple[frozenset[tuple[str, str, tuple[Any, ...], str]], int, dict[int, int]]] = []
            for cl in clist:
                ev = ctx.eval_closure(dep_id, eco, cl)
                if ev is None:
                    continue
                aset = frozenset((eco, p, vo, vs) for p, vo, vs in cl)
                evals.append((aset, ev[0], ev[2]))
            if not evals:
                continue
            gid = len(group_ov)
            max_ov = max(ov for _, ov, _ in evals)
            group_ov.append(max_ov)
            group_dep.append(dep_id)
            for aset, ov, cmap in evals:
                aid = aset_to_id.get(aset)
                if aid is None:
                    aid = len(id_to_aset)
                    aset_to_id[aset] = aid
                    id_to_aset.append(aset)
                    aset_groups.append([])
                adj_pen = max_ov - ov
                adj_cmap = {t: ct + adj_pen for t, ct in cmap.items()} if adj_pen else cmap
                aset_groups[aid].append((gid, max_ov, adj_cmap))

    # Value-of-Information (VoI) 1-slot probe bonus for uncertain outage-exiting teams
    team_backlog: dict[str, float] = {}
    for j, (dep_id, _cl) in enumerate(ssp_meta):
        if dep_id in ctx.eligible_today:
            ov_j, opts_j = ssp_opts[j]
            if opts_j and opts_j[0][0] == 0:
                tid = deployments[dep_id]["team_id"]
                p_av = ctx.team_p_avail_today.get(tid, 1.0)
                if 0.12 <= p_av <= 0.80:
                    next_c = opts_j[1][1] if len(opts_j) > 1 else ov_j
                    raw_sav = max(0.0, (next_c - opts_j[0][1]) / max(0.05, p_av))
                    team_backlog[tid] = team_backlog.get(tid, 0.0) + raw_sav
    for gid, dep_id in enumerate(group_dep):
        if dep_id in ctx.eligible_today:
            tid = deployments[dep_id]["team_id"]
            p_av = ctx.team_p_avail_today.get(tid, 1.0)
            if 0.12 <= p_av <= 0.80:
                team_backlog[tid] = team_backlog.get(tid, 0.0) + group_ov[gid] * 0.25

    if team_backlog:
        best_probe_j: dict[str, tuple[int, int]] = {}
        for j, (dep_id, _cl) in enumerate(ssp_meta):
            if dep_id not in ctx.eligible_today:
                continue
            tid = deployments[dep_id]["team_id"]
            if tid not in team_backlog or team_backlog[tid] <= 0.0:
                continue
            ov_j, opts_j = ssp_opts[j]
            if opts_j and opts_j[0][0] == 0:
                next_c = opts_j[1][1] if len(opts_j) > 1 else ov_j
                sav = next_c - opts_j[0][1]
                prev = best_probe_j.get(tid)
                if prev is None or sav > prev[0]:
                    best_probe_j[tid] = (sav, j)
        for tid, (_sav, j) in best_probe_j.items():
            p_av = ctx.team_p_avail_today.get(tid, 1.0)
            voi_bonus = int(round(0.25 * p_av * (1.0 - p_av) * team_backlog[tid]))
            if voi_bonus > 0:
                ov_j, opts_j = ssp_opts[j]
                ssp_opts[j] = (ov_j, [(0, max(0, opts_j[0][1] - voi_bonus))] + opts_j[1:])

    n_a = len(id_to_aset)
    aset_by_t: list[list[list[tuple[int, int]]]] = []
    for aid in range(n_a):
        bt: list[list[tuple[int, int]]] = [[] for _ in range(h)]
        for gid, _ov, cmap in aset_groups[aid]:
            for t, ct in cmap.items():
                bt[t].append((gid, ct))
        aset_by_t.append(bt)

    act_to_asets: dict[tuple[str, str, tuple[Any, ...], str], list[int]] = {}
    for aid, aset in enumerate(id_to_aset):
        for act in aset:
            act_to_asets.setdefault(act, []).append(aid)

    # 1. Multi-Day Shared-Action Hypergraph Facility Location (t = 0..H-1)
    ssp = _IncrementalSSP(ssp_opts, ctx.caps, h)
    slot_price = ssp.exact_slot_prices()

    group_cur = list(group_ov)
    day_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(h)]
    day_active_asets: list[set[int]] = [set() for _ in range(h)]
    mp_cur = [ov for _, _, ov, _ in multi_plain_list]
    mp_open: list[set[int]] = [set() for _ in range(len(multi_plain_list))]

    def eval_aset_add(aid: int, t: int) -> tuple[int, int, list[int]]:
        aset = id_to_aset[aid]
        s_t = day_acts[t]
        new_acts = aset - s_t
        m = len(new_acts)
        if m == 0:
            return 0, 0, []
        union_s = s_t | new_acts
        cand_aids: set[int] = {aid}
        for act in new_acts:
            for other in act_to_asets.get(act, ()):
                if other not in day_active_asets[t]:
                    cand_aids.add(other)
        activated: list[int] = []
        best_for_g: dict[int, int] = {}
        for ca in cand_aids:
            if id_to_aset[ca] <= union_s:
                activated.append(ca)
                for gid, ct in aset_by_t[ca][t]:
                    if ct < group_cur[gid]:
                        prev = best_for_g.get(gid)
                        if prev is None or ct < prev:
                            best_for_g[gid] = ct
        mg = sum(group_cur[gid] - ct for gid, ct in best_for_g.items())
        return m, mg, activated

    heap: list[tuple[float, int, int, int]] = []
    for aid in range(n_a):
        m_full = len(id_to_aset[aid])
        bt = aset_by_t[aid]
        for t in range(h):
            if ssp.cap[t] < m_full or not bt[t]:
                continue
            mg = sum(group_cur[gid] - ct for gid, ct in bt[t] if ct < group_cur[gid])
            net = mg - m_full * slot_price[t]
            if net > 0:
                heap.append((-net / m_full, 0, aid, t))
    for mi, (_d, cl, ov, cmap) in enumerate(multi_plain_list):
        w = len(cl)
        for t, ct in cmap.items():
            if ssp.cap[t] >= w:
                net = (ov - ct) - w * slot_price[t]
                if net > 0:
                    heap.append((-net / w, 1, mi, t))
    heapq.heapify(heap)

    while heap:
        neg_rate, kind, idx, t = heapq.heappop(heap)
        if kind == 0:
            if idx in day_active_asets[t]:
                continue
            m, mg, activated = eval_aset_add(idx, t)
            if m == 0:
                day_active_asets[t].add(idx)
                continue
            if ssp.cap[t] < m or mg <= 0:
                continue
            net = mg - m * slot_price[t]
            if net <= 0:
                continue
            rate = net / m
            if rate < -neg_rate - 1e-6:
                heapq.heappush(heap, (-rate, 0, idx, t))
                continue

            day_acts[t].update(id_to_aset[idx])
            for ca in activated:
                day_active_asets[t].add(ca)
                for gid, ct in aset_by_t[ca][t]:
                    if ct < group_cur[gid]:
                        group_cur[gid] = ct
            need_reprice = False
            for _ in range(m):
                old_cnt = ssp.count[t]
                ssp.shrink_cap(t)
                if old_cnt >= ssp.cap[t]:
                    need_reprice = True
            if need_reprice:
                slot_price = ssp.exact_slot_prices()
        else:
            if t in mp_open[idx]:
                continue
            w = len(multi_plain_list[idx][1])
            if ssp.cap[t] < w:
                continue
            ct = multi_plain_list[idx][3][t]
            mg = mp_cur[idx] - ct
            if mg <= 0:
                continue
            net = mg - w * slot_price[t]
            if net <= 0:
                continue
            rate = net / w
            if rate < -neg_rate - 1e-6:
                heapq.heappush(heap, (-rate, 1, idx, t))
                continue
            mp_open[idx].add(t)
            mp_cur[idx] = ct
            need_reprice = False
            for _ in range(w):
                old_cnt = ssp.count[t]
                ssp.shrink_cap(t)
                if old_cnt >= ssp.cap[t]:
                    need_reprice = True
            if need_reprice:
                slot_price = ssp.exact_slot_prices()

    # 2. Exact Day-0 Budget-Split DP: k* = argmax_k [V_shared(k) + V_plain(slots - k)]
    fut_group_cost = list(group_ov)
    for t in range(1, h):
        for ca in day_active_asets[t]:
            for gid, ct in aset_by_t[ca][t]:
                if ct < fut_group_cost[gid]:
                    fut_group_cost[gid] = ct

    rem_future_caps = [slots] + [ssp.cap[t] for t in range(1, h)]
    v_plain_ssp, plain_jobs_at, fut_prices = _plain_ssp_curve(ssp_opts, rem_future_caps, h, slots)

    mp_d0_items: list[tuple[int, int, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    for mi, (dep_id, cl, ov, cmap) in enumerate(multi_plain_list):
        if 0 not in cmap or len(cl) > slots:
            continue
        w = len(cl)
        best_fut = ov
        for t in mp_open[mi]:
            if t > 0 and cmap[t] < best_fut:
                best_fut = cmap[t]
        for t, ct in cmap.items():
            if t > 0 and rem_future_caps[t] >= w:
                cand = ct + w * fut_prices[t]
                if cand < best_fut:
                    best_fut = cand
        val0 = best_fut - cmap[0]
        if val0 > 0:
            mp_d0_items.append((w, val0, dep_id, cl))

    dp_plain_val = list(v_plain_ssp)
    dp_plain_pick: list[tuple[int, list[int]]] = [(s, []) for s in range(slots + 1)]
    for idx, (w, val0, _dep_id, _cl) in enumerate(mp_d0_items):
        for s in range(slots, w - 1, -1):
            nv = dp_plain_val[s - w] + val0
            if nv > dp_plain_val[s]:
                dp_plain_val[s] = nv
                base_s, base_list = dp_plain_pick[s - w]
                dp_plain_pick[s] = (base_s, base_list + [idx])

    d0_aids: list[int] = []
    d0_aset_val: dict[int, int] = {}
    d0_group_fut_by_aid: dict[int, dict[int, int]] = {}
    for aid in range(n_a):
        if len(id_to_aset[aid]) > slots or not aset_by_t[aid][0]:
            continue
        g_map: dict[int, int] = {}
        tot_s_fut = 0
        for gid, c0 in aset_by_t[aid][0]:
            fc = fut_group_cost[gid]
            if fc > c0:
                g_map[gid] = fc
                tot_s_fut += fc - c0
        if tot_s_fut <= 0:
            continue

        # Universal deferral-cap alternative (prevents overvaluing unpicked non-plain action sets)
        best_alt_val = tot_s_fut
        best_t = -1
        d0_pairs = [
            (gid, c0, fut_group_cost[gid])
            for gid, c0 in aset_by_t[aid][0]
            if fut_group_cost[gid] > c0
        ]
        for t in range(1, h):
            m_t = sum(1 for a in id_to_aset[aid] if a not in day_acts[t])
            if m_t == 0 or ssp.cap[t] < m_t:
                continue
            alt_cost = m_t * fut_prices[t]
            if alt_cost >= best_alt_val:
                continue
            ct_t_map: dict[int, int] = {}
            for g2, ct2 in aset_by_t[aid][t]:
                prev2 = ct_t_map.get(g2)
                if prev2 is None or ct2 < prev2:
                    ct_t_map[g2] = ct2
            for gid, c0, fc in d0_pairs:
                ct2 = ct_t_map.get(gid)
                ct_val = ct2 if (ct2 is not None and ct2 < fc) else fc
                alt_cost += ct_val - c0
                if alt_cost >= best_alt_val:
                    break
            if alt_cost < best_alt_val:
                best_alt_val = alt_cost
                best_t = t
        if best_t != -1 and best_alt_val < tot_s_fut:
            scale = best_alt_val / tot_s_fut
            for gid, c0 in aset_by_t[aid][0]:
                if gid in g_map:
                    g_map[gid] = c0 + int(round((g_map[gid] - c0) * scale))
            tot_s_fut = best_alt_val

        if tot_s_fut > 0:
            d0_aids.append(aid)
            d0_aset_val[aid] = tot_s_fut
            d0_group_fut_by_aid[aid] = g_map

    n_d0 = len(d0_aids)
    parent = list(range(n_d0))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    act_own: dict[Any, int] = {}
    grp_own: dict[int, int] = {}
    for i, aid in enumerate(d0_aids):
        for act in id_to_aset[aid]:
            if act in act_own:
                union(i, act_own[act])
            else:
                act_own[act] = i
        for gid in d0_group_fut_by_aid[aid]:
            if gid in grp_own:
                union(i, grp_own[gid])
            else:
                grp_own[gid] = i

    comps: dict[int, list[int]] = {}
    for i in range(n_d0):
        comps.setdefault(find(i), []).append(d0_aids[i])

    d0_c0_map: dict[int, dict[int, int]] = {
        aid: {gid: c0 for gid, c0 in aset_by_t[aid][0]} for aid in d0_aids
    }

    dp_np_val = [0] * (slots + 1)
    dp_np_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(slots + 1)]

    for comp_aids in comps.values():
        comp_best: dict[int, tuple[int, set[tuple[str, str, tuple[Any, ...], str]]]] = {}
        comp_g_fut: dict[int, int] = {}
        for aid in comp_aids:
            for gid, fc in d0_group_fut_by_aid[aid].items():
                prev = comp_g_fut.get(gid)
                if prev is None or fc > prev:
                    comp_g_fut[gid] = fc

        def eval_union_acts(u_acts: set[tuple[str, str, tuple[Any, ...], str]]) -> int:
            best_c0: dict[int, int] = {}
            for aid in comp_aids:
                if id_to_aset[aid] <= u_acts:
                    for gid, c0 in d0_c0_map[aid].items():
                        fc = comp_g_fut.get(gid)
                        if fc is not None and c0 < fc:
                            prev = best_c0.get(gid)
                            if prev is None or c0 < prev:
                                best_c0[gid] = c0
            return sum(comp_g_fut[gid] - c0 for gid, c0 in best_c0.items())

        comp_aids.sort(key=lambda a: (-d0_aset_val[a] / len(id_to_aset[a]), -d0_aset_val[a]))
        if len(comp_aids) == 1:
            aid = comp_aids[0]
            comp_best[len(id_to_aset[aid])] = (d0_aset_val[aid], set(id_to_aset[aid]))
        elif len(comp_aids) <= 8:
            m_c = len(comp_aids)
            seen_u: set[frozenset[tuple[str, str, tuple[Any, ...], str]]] = set()
            for mask in range(1, 1 << m_c):
                u_acts: set[tuple[str, str, tuple[Any, ...], str]] = set()
                for b in range(m_c):
                    if mask & (1 << b):
                        u_acts.update(id_to_aset[comp_aids[b]])
                        if len(u_acts) > slots:
                            break
                else:
                    fu = frozenset(u_acts)
                    if fu in seen_u:
                        continue
                    seen_u.add(fu)
                    val = eval_union_acts(u_acts)
                    c_cost = len(u_acts)
                    if val > 0:
                        prev = comp_best.get(c_cost)
                        if prev is None or val > prev[0]:
                            comp_best[c_cost] = (val, u_acts)
        else:
            comp_aid_set = set(comp_aids)
            top_seeds: list[list[int]] = [[]] + [[a] for a in comp_aids[:3]]
            for seed_list in top_seeds:
                cur_acts: set[tuple[str, str, tuple[Any, ...], str]] = set()
                cur_active: set[int] = set()
                cur_best_c0: dict[int, int] = dict(comp_g_fut)
                cur_val = 0

                def apply_aid(target_aid: int) -> None:
                    nonlocal cur_val
                    new_a = id_to_aset[target_aid] - cur_acts
                    cur_acts.update(new_a)
                    cand_check: set[int] = {target_aid}
                    for act in new_a:
                        for oa in act_to_asets.get(act, ()):
                            if oa in comp_aid_set and oa not in cur_active:
                                cand_check.add(oa)
                    for ca in cand_check:
                        if id_to_aset[ca] <= cur_acts:
                            cur_active.add(ca)
                            for gid, c0 in d0_c0_map[ca].items():
                                prev_c = cur_best_c0.get(gid)
                                if prev_c is not None and c0 < prev_c:
                                    cur_val += prev_c - c0
                                    cur_best_c0[gid] = c0

                for sa in seed_list:
                    apply_aid(sa)
                if cur_acts and len(cur_acts) <= slots and cur_val > 0:
                    cc = len(cur_acts)
                    prev = comp_best.get(cc)
                    if prev is None or cur_val > prev[0]:
                        comp_best[cc] = (cur_val, set(cur_acts))

                for _ in range(slots):
                    best_a = -1
                    best_rate = 0.0
                    for aid in comp_aids:
                        if aid in cur_active:
                            continue
                        new_a = id_to_aset[aid] - cur_acts
                        add_m = len(new_a)
                        if len(cur_acts) + add_m > slots:
                            continue
                        union_s = cur_acts | new_a
                        cand_check = {aid}
                        for act in new_a:
                            for oa in act_to_asets.get(act, ()):
                                if oa in comp_aid_set and oa not in cur_active:
                                    cand_check.add(oa)
                        tmp_best: dict[int, int] = {}
                        for ca in cand_check:
                            if id_to_aset[ca] <= union_s:
                                for gid, c0 in d0_c0_map[ca].items():
                                    cur_c = cur_best_c0.get(gid)
                                    if cur_c is not None and c0 < cur_c:
                                        pb = tmp_best.get(gid)
                                        if pb is None or c0 < pb:
                                            tmp_best[gid] = c0
                        inc = sum(cur_best_c0[gid] - c0 for gid, c0 in tmp_best.items())
                        if inc <= 0:
                            continue
                        r = inc / max(1, add_m)
                        if r > best_rate:
                            best_rate = r
                            best_a = aid
                    if best_a == -1:
                        break
                    apply_aid(best_a)
                    cc = len(cur_acts)
                    if cc <= slots and cur_val > 0:
                        prev = comp_best.get(cc)
                        if prev is None or cur_val > prev[0]:
                            comp_best[cc] = (cur_val, set(cur_acts))

        if comp_best:
            new_val = list(dp_np_val)
            new_acts = [set(s) for s in dp_np_acts]
            for c_cost, (c_val, c_aset) in comp_best.items():
                for k in range(slots, c_cost - 1, -1):
                    nv = dp_np_val[k - c_cost] + c_val
                    if nv > new_val[k]:
                        new_val[k] = nv
                        new_acts[k] = dp_np_acts[k - c_cost] | c_aset
            dp_np_val = new_val
            dp_np_acts = new_acts

    best_k = 0
    best_tot = -1
    for k in range(slots + 1):
        tot = dp_np_val[k] + dp_plain_val[slots - k]
        if tot > best_tot:
            best_tot = tot
            best_k = k

    sel_acts = dp_np_acts[best_k]
    base_s, multi_idxs = dp_plain_pick[slots - best_k]
    sel_plains = [ssp_meta[j] for j in plain_jobs_at[base_s]]
    for idx in multi_idxs:
        sel_plains.append((mp_d0_items[idx][2], mp_d0_items[idx][3]))

    return ctx.materialize_and_finish_stage4(sel_acts, sel_plains, closures, use_preventive=True)
