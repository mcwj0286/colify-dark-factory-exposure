"""Reproducible multi-seed, multi-profile benchmark & ablation harness for Stage 1 Exposure planner.

Supports both:
- Official `world_1.World` + `world_1.audit` verification (`run_quarter`)
- Fast exact in-memory replay (`fast_run_quarter`, verified bit-identical to `world_1.World`)
  for rapid multi-profile ablations.
"""
from __future__ import annotations

import argparse
import heapq
import math
import pathlib
import statistics
import sys
import time
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HARNESS_TEST_DIR = pathlib.Path(
    "/home/johnmok/.local/share/band/buildathon-ws/starfield-buildathon-2026/challenges/exposure/test"
)
if str(HARNESS_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_TEST_DIR))
if str(REPO_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "app"))

import held  # type: ignore  # noqa: E402
import world_1  # type: ignore  # noqa: E402
import planner as prod_planner  # type: ignore  # noqa: E402

PlannerFn = Callable[
    [
        int,
        int,
        dict[str, dict[str, Any]],
        dict[str, list[str]],
        dict[str, dict[str, Any]],
        list[dict[str, Any]],
        dict[str, Any] | None,
    ],
    list[dict[str, str]],
]


# ---------------------------------------------------------------------------
# Fast in-memory Stage 1 service compatible with world_1.World & world_1.audit
# ---------------------------------------------------------------------------


class LocalService:
    """In-memory Stage 1 service implementing the exact World contract & timing build_plan."""

    def __init__(self, planner_fn: PlannerFn):
        self.planner_fn = planner_fn
        self.plan_times_ms: list[float] = []
        self.reset_state()

    def reset_state(self) -> None:
        self.deployments: dict[str, dict[str, Any]] = {}
        self.releases: dict[str, list[str]] = {}
        self.release_sets: dict[str, set[str]] = {}
        self.advisories: dict[str, dict[str, Any]] = {}
        self.adv_by_pkg: dict[str, list[str]] = {}
        self.open_exposures: dict[str, dict[str, dict[str, Any]]] = {}
        self.past_plan_slots: list[tuple[int, int]] = []
        self.accepted_day: int = 0

    def reset(self, body: dict[str, Any]) -> None:
        self.reset_state()
        for dep in body["deployments"]:
            dep_id = dep["deployment_id"]
            self.deployments[dep_id] = {
                "deployment_id": dep_id,
                "team_id": dep["team_id"],
                "criticality": dep["criticality"],
                "windows": list(dep["windows"]),
                "packages": {},
                "last_scan_day": None,
            }
            self.open_exposures[dep_id] = {}

    def _recompute_dep_exposures(self, dep_id: str, day: int) -> None:
        dep = self.deployments[dep_id]
        pkgs = dep["packages"]
        holding: dict[str, tuple[str, str]] = {}
        for pkg, ver in pkgs.items():
            for adv_id in self.adv_by_pkg.get(pkg, ()):
                if world_1.inside(ver, self.advisories[adv_id]["ranges"]):
                    holding[adv_id] = (pkg, ver)
        held_map = self.open_exposures[dep_id]
        for adv_id in [a for a in held_map if a not in holding]:
            del held_map[adv_id]
        for adv_id, (pkg, ver) in holding.items():
            if adv_id in held_map:
                held_map[adv_id]["version"] = ver
            else:
                sev = self.advisories[adv_id]["severity"]
                held_map[adv_id] = {
                    "deployment_id": dep_id,
                    "advisory_id": adv_id,
                    "package": pkg,
                    "version": ver,
                    "opened_day": day,
                    "fix_by": world_1.fix_by(day, sev),
                }

    def _build_exposure_rows(self, as_of_day: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for dep_id in sorted(self.open_exposures):
            held_map = self.open_exposures[dep_id]
            for adv_id in sorted(held_map):
                e = held_map[adv_id]
                adv = self.advisories[adv_id]
                rows.append(
                    {
                        "deployment_id": dep_id,
                        "advisory_id": adv_id,
                        "package": e["package"],
                        "version": e["version"],
                        "opened_day": e["opened_day"],
                        "fix_by": e["fix_by"],
                        "exploited": adv["exploited_day"] is not None,
                        "overdue": as_of_day > e["fix_by"],
                    }
                )
        return rows

    def post(self, path: str, token: str, body: dict[str, Any], key: str) -> tuple[int, dict[str, Any]]:
        del token, key
        day = body["day"]

        if path == "/releases":
            pkg = body["package"]
            ver = body["version"]
            rset = self.release_sets.setdefault(pkg, set())
            if ver not in rset:
                rset.add(ver)
                rlist = self.releases.setdefault(pkg, [])
                rlist.append(ver)
                rlist.sort(key=world_1.version)
            self.accepted_day = max(self.accepted_day, day)
            return 201, {"release": dict(body)}

        if path == "/advisories":
            adv_id = body["advisory_id"]
            pkg = body["package"]
            rec = {
                "advisory_id": adv_id,
                "package": pkg,
                "ranges": [dict(r) for r in body["ranges"]],
                "severity": body["severity"],
                "likelihood": body["likelihood"],
                "published_day": day,
                "exploited_day": None,
            }
            self.advisories[adv_id] = rec
            self.adv_by_pkg.setdefault(pkg, []).append(adv_id)
            for dep_id, dep in self.deployments.items():
                if pkg in dep["packages"]:
                    self._recompute_dep_exposures(dep_id, day)
            self.accepted_day = max(self.accepted_day, day)
            return 201, {"advisory": dict(rec)}

        if path.startswith("/advisories/") and path.endswith("/exploited"):
            adv_id = path.split("/")[2]
            self.advisories[adv_id]["exploited_day"] = day
            self.accepted_day = max(self.accepted_day, day)
            return 200, {"advisory": dict(self.advisories[adv_id])}

        if path.startswith("/deployments/") and path.endswith("/scans"):
            dep_id = path.split("/")[2]
            dep = self.deployments[dep_id]
            dep["packages"] = {row["package"]: row["version"] for row in body["packages"]}
            dep["last_scan_day"] = day
            self._recompute_dep_exposures(dep_id, day)
            self.accepted_day = max(self.accepted_day, day)
            return 200, {"deployment": self._dep_response(dep_id)}

        if path.startswith("/deployments/") and path.endswith("/changes"):
            dep_id = path.split("/")[2]
            dep = self.deployments[dep_id]
            if "criticality" in body:
                dep["criticality"] = body["criticality"]
            if "windows" in body:
                dep["windows"] = list(body["windows"])
            self.accepted_day = max(self.accepted_day, day)
            return 200, {"deployment": self._dep_response(dep_id)}

        if path == "/tokens":
            self.accepted_day = max(self.accepted_day, day)
            out = {k: v for k, v in body.items() if k != "token"}
            return 200, {"token": out}

        if path == "/plans":
            slots = body["slots"]
            exp_rows = self._build_exposure_rows(self.accepted_day)
            t0 = time.perf_counter()
            upgrades = self.planner_fn(
                day,
                slots,
                self.deployments,
                self.releases,
                self.advisories,
                exp_rows,
                {"past_plan_slots": list(self.past_plan_slots)},
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.plan_times_ms.append(dt_ms)
            self.past_plan_slots.append((day, slots))
            self.accepted_day = max(self.accepted_day, day)
            return 201, {"plan": {"day": day, "slots": slots, "upgrades": upgrades}}

        raise ValueError(f"Unhandled POST path: {path}")

    def _dep_response(self, dep_id: str) -> dict[str, Any]:
        dep = self.deployments[dep_id]
        return {
            "deployment_id": dep["deployment_id"],
            "team_id": dep["team_id"],
            "criticality": dep["criticality"],
            "windows": list(dep["windows"]),
            "packages": [{"package": p, "version": v} for p, v in sorted(dep["packages"].items())],
            "last_scan_day": dep["last_scan_day"],
        }

    def get(self, path: str, token: str, **params: Any) -> dict[str, Any]:
        del token
        if path == "/exposures":
            rows = self._build_exposure_rows(self.accepted_day)
            after = params.get("after")
            if after:
                a_dep, a_adv = after.split("/")
                rows = [r for r in rows if (r["deployment_id"], r["advisory_id"]) > (a_dep, a_adv)]
            limit = int(params.get("limit", 100))
            page = rows[:limit]
            return {"exposures": page, "has_more": len(rows) > limit}

        if path.startswith("/deployments/"):
            dep_id = path.split("/")[2]
            return {"deployment": self._dep_response(dep_id)}

        if path.startswith("/advisories/"):
            adv_id = path.split("/")[2]
            return {"advisory": dict(self.advisories[adv_id])}

        if path == "/summary":
            rows = self._build_exposure_rows(self.accepted_day)
            risk = sum(
                world_1.weight(
                    self.deployments[r["deployment_id"]]["criticality"],
                    self.advisories[r["advisory_id"]]["severity"],
                    self.advisories[r["advisory_id"]]["exploited_day"],
                    self.accepted_day,
                    r["fix_by"],
                )
                for r in rows
            )
            return {
                "day": self.accepted_day,
                "open_exposures": len(rows),
                "overdue": sum(1 for r in rows if r["overdue"]),
                "exploited_open": sum(1 for r in rows if r["exploited"]),
                "risk": risk,
            }

        raise ValueError(f"Unhandled GET path: {path}")


# ---------------------------------------------------------------------------
# Fast exact Stage 1 replay (verified bit-identical to world_1.World!)
# ---------------------------------------------------------------------------


def fast_run_quarter(
    quarter: dict[str, Any],
    planner_fn: PlannerFn,
    *,
    diagnose: bool = False,
) -> tuple[int, list[float], dict[str, int]]:
    """Fast exact replay of `world_1.World` enforcing Rule 3 & Rule 4 and exact daily loss."""
    reset = quarter["reset"]
    deployments: dict[str, dict[str, Any]] = {}
    truth: dict[str, dict[str, str]] = {}
    open_exp: dict[str, dict[str, dict[str, Any]]] = {}  # dep_id -> adv_id -> exp
    began: dict[tuple[str, str], int] = {}

    for dep in reset["deployments"]:
        did = dep["deployment_id"]
        deployments[did] = {
            "deployment_id": did,
            "team_id": dep["team_id"],
            "criticality": dep["criticality"],
            "windows": list(dep["windows"]),
            "packages": {},
            "last_scan_day": None,
        }
        truth[did] = dict(quarter["initial"].get(did, {}))
        open_exp[did] = {}

    releases: dict[str, list[str]] = {}
    release_sets: dict[str, set[str]] = {}
    advisories: dict[str, dict[str, Any]] = {}
    adv_by_pkg: dict[str, list[tuple[str, list[Any]]]] = {}  # pkg -> [(adv_id, parsed_ranges)]
    pkg_deps: dict[str, set[str]] = {}  # pkg -> set of dep_ids currently running pkg
    past_plan_slots: list[tuple[int, int]] = []
    plan_times_ms: list[float] = []
    total_loss = 0
    accepted_day = 0

    diag = {
        "total": 0,
        "unfixable": 0,
        "out_of_window": 0,
        "fixable_in_window": 0,
        "overdue": 0,
        "exploited": 0,
        "slots_total": 0,
        "slots_used_reac": 0,
        "slots_used_prev": 0,
    }

    parse_v = prod_planner.parse_version
    parse_r = prod_planner._parse_ranges
    in_r = prod_planner.version_in_parsed_ranges

    def update_dep_pkg_exposures(did: str, pkg: str, ver: str | None, day: int) -> None:
        held_map = open_exp[did]
        for adv_id, pr in adv_by_pkg.get(pkg, ()):
            hit = ver is not None and in_r(parse_v(ver), pr)
            if hit:
                if adv_id in held_map:
                    held_map[adv_id]["version"] = ver
                else:
                    sev = advisories[adv_id]["severity"]
                    held_map[adv_id] = {
                        "deployment_id": did,
                        "advisory_id": adv_id,
                        "package": pkg,
                        "version": ver,
                        "opened_day": day,
                        "fix_by": world_1.fix_by(day, sev),
                    }
            else:
                held_map.pop(adv_id, None)

    for ev in quarter["days"]:
        day = ev["day"]
        dow = day % 7

        # 1. Releases
        for rel in ev["releases"]:
            pkg, ver = rel["package"], rel["version"]
            rset = release_sets.setdefault(pkg, set())
            if ver not in rset:
                rset.add(ver)
                rlist = releases.setdefault(pkg, [])
                rlist.append(ver)
                rlist.sort(key=parse_v)
            accepted_day = max(accepted_day, day)

        # 2. Advisories
        for adv in ev["advisories"]:
            aid = adv["advisory_id"]
            pkg = adv["package"]
            rec = {
                "advisory_id": aid,
                "package": pkg,
                "ranges": [dict(r) for r in adv["ranges"]],
                "severity": adv["severity"],
                "likelihood": adv["likelihood"],
                "published_day": day,
                "exploited_day": None,
            }
            advisories[aid] = rec
            pr = parse_r(rec["ranges"])
            adv_by_pkg.setdefault(pkg, []).append((aid, pr))
            for did in pkg_deps.get(pkg, ()):
                ver = deployments[did]["packages"][pkg]
                if in_r(parse_v(ver), pr):
                    open_exp[did][aid] = {
                        "deployment_id": did,
                        "advisory_id": aid,
                        "package": pkg,
                        "version": ver,
                        "opened_day": day,
                        "fix_by": world_1.fix_by(day, rec["severity"]),
                    }
            accepted_day = max(accepted_day, day)

        # 3. Exploited
        for aid in ev["exploited"]:
            advisories[aid]["exploited_day"] = day
            accepted_day = max(accepted_day, day)

        # 4. Changes
        for ch in ev.get("changes", ()):
            dep = deployments[ch["deployment_id"]]
            if "criticality" in ch:
                dep["criticality"] = ch["criticality"]
            if "windows" in ch:
                dep["windows"] = list(ch["windows"])
            accepted_day = max(accepted_day, day)

        # 5. Teams' own deploys -> truth
        for ch in ev["deploys"]:
            running = truth[ch["deployment_id"]]
            for pkg, ver in ch["packages"].items():
                if ver is None:
                    running.pop(pkg, None)
                else:
                    running[pkg] = ver

        # 6. Scanner reports every deployment whose truth != reported
        for did, running in truth.items():
            dep = deployments[did]
            old_pkgs = dep["packages"]
            if dep["last_scan_day"] is None or running != old_pkgs:
                changed_pkgs = set(old_pkgs.keys()) | set(running.keys())
                for pkg in changed_pkgs:
                    old_v = old_pkgs.get(pkg)
                    new_v = running.get(pkg)
                    if old_v != new_v:
                        if old_v is not None and new_v is None:
                            pkg_deps[pkg].discard(did)
                        elif old_v is None and new_v is not None:
                            pkg_deps.setdefault(pkg, set()).add(did)
                        update_dep_pkg_exposures(did, pkg, new_v, day)
                dep["packages"] = dict(running)
                dep["last_scan_day"] = day
                accepted_day = max(accepted_day, day)

        # 7. Plan
        slots = ev["slots"]
        exp_rows: list[dict[str, Any]] = []
        open_pairs_today: set[tuple[str, str]] = set()
        for did, held_map in open_exp.items():
            for aid, e in held_map.items():
                adv = advisories[aid]
                open_pairs_today.add((did, e["package"]))
                exp_rows.append(
                    {
                        "deployment_id": did,
                        "advisory_id": aid,
                        "package": e["package"],
                        "version": e["version"],
                        "opened_day": e["opened_day"],
                        "fix_by": e["fix_by"],
                        "exploited": adv["exploited_day"] is not None,
                        "overdue": accepted_day > e["fix_by"],
                    }
                )

        t0 = time.perf_counter()
        upgrades = planner_fn(
            day,
            slots,
            deployments,
            releases,
            advisories,
            exp_rows,
            {"past_plan_slots": list(past_plan_slots)},
        )
        plan_times_ms.append((time.perf_counter() - t0) * 1000.0)
        past_plan_slots.append((day, slots))
        accepted_day = max(accepted_day, day)

        # Validate Rule 3
        if len(upgrades) > slots:
            raise AssertionError(f"day {day}: len(upgrades)={len(upgrades)} > slots={slots}")
        done: set[tuple[str, str]] = set()
        diag["slots_total"] += slots
        for u in upgrades:
            did, pkg, ver = u["deployment_id"], u["package"], u["version"]
            dep = deployments[did]
            if dow not in dep["windows"]:
                raise AssertionError(f"day {day}: {did} outside window")
            running_v = dep["packages"].get(pkg)
            if running_v is None:
                raise AssertionError(f"day {day}: {did} does not run {pkg}")
            if ver not in release_sets.get(pkg, ()) or parse_v(ver) <= parse_v(running_v):
                raise AssertionError(f"day {day}: invalid target {pkg} {ver} vs {running_v}")
            pair = (did, pkg)
            if pair in done:
                raise AssertionError(f"day {day}: duplicate {pair}")
            done.add(pair)
            if pair in open_pairs_today:
                diag["slots_used_reac"] += 1
            else:
                diag["slots_used_prev"] += 1

        # Validate Rule 4
        if len(upgrades) < slots:
            for e in exp_rows:
                did, pkg, aid = e["deployment_id"], e["package"], e["advisory_id"]
                if (did, pkg) in done:
                    continue
                if dow not in deployments[did]["windows"]:
                    continue
                run_v = parse_v(e["version"])
                pr = parse_r(advisories[aid]["ranges"])
                for rv in releases.get(pkg, ()):
                    if parse_v(rv) > run_v and not in_r(parse_v(rv), pr):
                        raise AssertionError(
                            f"day {day}: Rule 4 violated: {len(upgrades)}/{slots} while ({did},{pkg})->{rv} closes {aid}"
                        )

        # Apply upgrades to truth (note: scanner won't report until tomorrow, just like world_1.World!)
        upgraded_truth_pairs: list[tuple[str, str]] = []
        for u in upgrades:
            did, pkg, ver = u["deployment_id"], u["package"], u["version"]
            truth[did][pkg] = ver
            upgraded_truth_pairs.append((did, pkg))

        # Compute truth exposures at end of day (note: truth differs from reported ONLY on upgraded_truth_pairs!)
        # Update a copy of open_exp for upgraded pairs to tally exact truth loss
        upgraded_by_dep: dict[str, set[str]] = {}
        for did, pkg in upgraded_truth_pairs:
            upgraded_by_dep.setdefault(did, set()).add(pkg)

        new_began: dict[tuple[str, str], int] = {}
        for did, held_map in open_exp.items():
            crit = deployments[did]["criticality"]
            dep_upg_pkgs = upgraded_by_dep.get(did)
            if not dep_upg_pkgs:
                for aid, e in held_map.items():
                    pair = (did, aid)
                    b = began.get(pair, day)
                    new_began[pair] = b
                    adv = advisories[aid]
                    due = world_1.fix_by(b, adv["severity"])
                    w = world_1.weight(crit, adv["severity"], adv["exploited_day"], day, due)
                    total_loss += w
                    if diagnose:
                        diag["total"] += w
                        if day > due:
                            diag["overdue"] += w
                        if adv["exploited_day"] is not None and adv["exploited_day"] <= day:
                            diag["exploited"] += w
                        # classify unfixable vs out_of_window vs fixable_in_window
                        pkg = e["package"]
                        run_v = parse_v(e["version"])
                        pr = parse_r(adv["ranges"])
                        fixable = any(parse_v(rv) > run_v and not in_r(parse_v(rv), pr) for rv in releases.get(pkg, ()))
                        if not fixable:
                            diag["unfixable"] += w
                        elif dow not in deployments[did]["windows"]:
                            diag["out_of_window"] += w
                        else:
                            diag["fixable_in_window"] += w
            else:
                # Re-evaluate exposures for upgraded packages; keep non-upgraded packages from held_map
                for aid, e in held_map.items():
                    if e["package"] in dep_upg_pkgs:
                        continue
                    pair = (did, aid)
                    b = began.get(pair, day)
                    new_began[pair] = b
                    adv = advisories[aid]
                    due = world_1.fix_by(b, adv["severity"])
                    w = world_1.weight(crit, adv["severity"], adv["exploited_day"], day, due)
                    total_loss += w
                    if diagnose:
                        diag["total"] += w
                        if day > due:
                            diag["overdue"] += w
                        if adv["exploited_day"] is not None and adv["exploited_day"] <= day:
                            diag["exploited"] += w
                for pkg in dep_upg_pkgs:
                    ver = truth[did][pkg]
                    vt = parse_v(ver)
                    for aid, pr in adv_by_pkg.get(pkg, ()):
                        if in_r(vt, pr):
                            pair = (did, aid)
                            b = began.get(pair, day)
                            new_began[pair] = b
                            adv = advisories[aid]
                            due = world_1.fix_by(b, adv["severity"])
                            w = world_1.weight(crit, adv["severity"], adv["exploited_day"], day, due)
                            total_loss += w
                            if diagnose:
                                diag["total"] += w
                                if day > due:
                                    diag["overdue"] += w
                                if adv["exploited_day"] is not None and adv["exploited_day"] <= day:
                                    diag["exploited"] += w

        began = new_began

    return total_loss, plan_times_ms, diag


# ---------------------------------------------------------------------------
# Ultra-fast precomputed solver helpers (25x faster!)
# ---------------------------------------------------------------------------

parse_version = prod_planner.parse_version
_parse_ranges = prod_planner._parse_ranges
version_in_parsed_ranges = prod_planner.version_in_parsed_ranges
fix_by_for = prod_planner.fix_by_for
_sorted_releases = prod_planner._sorted_releases


def _next_window_day(day: int, windows: list[int]) -> int:
    wset = set(windows)
    for dt in range(1, 8):
        if (day + dt) % 7 in wset:
            return day + dt
    return day + 7


def _expected_wait_days(windows: list[int]) -> float:
    wset = set(windows)
    total = 0
    for r in range(7):
        for dt in range(7):
            if (r + dt) % 7 in wset:
                total += dt
                break
    return total / 7.0


def _estimate_tau(advisories: dict[str, dict[str, Any]], prior_tau: float = 10.0, prior_k: float = 5.0) -> float:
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
        if raw > 0 and alpha > 0 and eff == 0:
            eff = 1
        caps.append(eff)
    return caps


class FastDayContext:
    """Precomputes per-advisory daily multipliers and per-(pkg, ver) active advisories ONCE per call."""

    def __init__(
        self,
        day: int,
        horizon: int,
        releases: dict[str, list[str]],
        advisories: dict[str, dict[str, Any]],
        *,
        bayesian: bool,
        tau: float,
    ):
        self.day = day
        self.horizon = horizon
        self.bayesian = bayesian
        self.tau = tau
        self.sorted_rels = _sorted_releases(releases)
        self.advisories = advisories

        # Precompute 1 - exp(-dt / tau) for dt = 0..horizon-1
        inv_tau = 1.0 / tau
        self.decay = [0.0 if dt == 0 else (1.0 - math.exp(-dt * inv_tau)) for dt in range(horizon)]

        # Precompute per-advisory severity * exploit_mult[dt] (crit=1, no overdue yet)
        self.adv_base_series: dict[str, list[float]] = {}
        self.pkg_advs: dict[str, list[tuple[str, dict[str, Any], list[Any]]]] = {}
        for aid, adv in advisories.items():
            pr = _parse_ranges(adv["ranges"])
            self.pkg_advs.setdefault(adv["package"], []).append((aid, adv, pr))

        # Lazy cache for per-package version -> list of hitting advisory IDs
        self._pkg_ver_hits: dict[str, list[tuple[str, list[str]]]] = {}

    def adv_series(self, aid: str) -> list[float]:
        s = self.adv_base_series.get(aid)
        if s is not None:
            return s
        adv = self.advisories[aid]
        sev = float(adv["severity"])
        ed = adv.get("exploited_day")
        if ed is not None and ed <= self.day:
            s = [sev * 10.0] * self.horizon
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                s = [sev] * self.horizon
            else:
                if self.bayesian:
                    age = max(0, self.day - adv["published_day"])
                    s_a = math.exp(-age / self.tau)
                    p_cond = (p * s_a) / ((1.0 - p) + p * s_a)
                else:
                    p_cond = p
                nine_p = 9.0 * p_cond
                s = [sev * (1.0 + nine_p * d) for d in self.decay]
        self.adv_base_series[aid] = s
        return s

    def adv_cum_unit(self, aid: str, fix_by: int, end_dt: int) -> float:
        """Unit (crit=1) cumulative expected loss over dt = 0..end_dt-1."""
        s = self.adv_series(aid)
        fb_dt = fix_by - self.day
        total = 0.0
        for dt in range(end_dt):
            total += s[dt] * (5.0 if dt > fb_dt else 1.0)
        return total

    def pkg_version_hits(self, pkg: str) -> list[tuple[tuple[int, int, int], str, tuple[str, ...]]]:
        """For each released version of `pkg`, return (v_tuple, v_str, hitting_adv_ids)."""
        cached = self._pkg_ver_hits.get(pkg)
        if cached is not None:
            return cached  # type: ignore[return-value]
        rels = self.sorted_rels.get(pkg, [])
        padvs = self.pkg_advs.get(pkg, [])
        res: list[tuple[tuple[int, int, int], str, tuple[str, ...]]] = []
        for vt, vs in rels:
            if not padvs:
                res.append((vt, vs, ()))
            else:
                hits = tuple(aid for aid, _adv, pr in padvs if version_in_parsed_ranges(vt, pr))
                res.append((vt, vs, hits))
        self._pkg_ver_hits[pkg] = res  # type: ignore[assignment]
        return res

    def best_target(
        self,
        crit: int,
        pkg: str,
        running: str,
        open_exps: list[dict[str, Any]],
        eval_dt: int,
    ) -> tuple[str | None, float, list[tuple[str, int, int]]]:
        """Fast O(1)-common-case best target version selector.

        Returns (best_v, gain_over_eval_dt, delta_items[(aid, fix_by, sign)]).
        """
        vhits = self.pkg_version_hits(pkg)
        if not vhits:
            return None, 0.0, []
        run_v = parse_version(running)

        # Fast path: check newest version first! If it has ZERO hitting advisories, it closes ALL
        # open exposures, opens ZERO new ones, and is the newest version -> unbeatable!
        last_vt, last_vs, last_hits = vhits[-1]
        if last_vt <= run_v:
            return None, 0.0, []

        open_fb = {e["advisory_id"]: e["fix_by"] for e in open_exps}
        if not last_hits:
            delta_items = [(aid, fb, 1) for aid, fb in open_fb.items()]
            gain = crit * sum(self.adv_cum_unit(aid, fb, eval_dt) for aid, fb in open_fb.items())
            return last_vs, gain, delta_items

        # General path: evaluate all versions > running
        cur_unit = sum(self.adv_cum_unit(aid, fb, eval_dt) for aid, fb in open_fb.items())
        best_v: str | None = None
        best_key: tuple[float, int, int] | None = None
        best_res_unit = cur_unit
        best_hits: tuple[str, ...] = ()
        best_closes = False

        for idx, (vt, vs, hits) in enumerate(vhits):
            if vt <= run_v:
                continue
            hit_set = set(hits)
            closes_any = any(aid not in hit_set for aid in open_fb)
            if not closes_any:
                continue
            res_u = 0.0
            for aid in hits:
                fb = open_fb.get(aid)
                if fb is None:
                    fb = fix_by_for(self.day, self.advisories[aid]["severity"])
                res_u += self.adv_cum_unit(aid, fb, eval_dt)
            key = (-round(res_u, 6), -len(hits), idx)
            if best_key is None or key > best_key:
                best_key = key
                best_v = vs
                best_res_unit = res_u
                best_hits = hits
                best_closes = True

        if not best_closes or best_v is None:
            return None, 0.0, []

        hit_set = set(best_hits)
        delta_items: list[tuple[str, int, int]] = []
        for aid, fb in open_fb.items():
            if aid not in hit_set:
                delta_items.append((aid, fb, 1))
        for aid in best_hits:
            if aid not in open_fb:
                delta_items.append((aid, fix_by_for(self.day, self.advisories[aid]["severity"]), -1))

        return best_v, crit * (cur_unit - best_res_unit), delta_items

    def daily_delta_series(self, crit: int, delta_items: list[tuple[str, int, int]]) -> list[float]:
        series = [0.0] * self.horizon
        for aid, fb, sign in delta_items:
            s = self.adv_series(aid)
            fb_dt = fb - self.day
            cs = crit * sign
            for dt in range(self.horizon):
                series[dt] += cs * s[dt] * (5.0 if dt > fb_dt else 1.0)
        return series


# ---------------------------------------------------------------------------
# Exact (H+1)-node Johnson-Potential Successive Shortest Path Min-Cost Solver
# ---------------------------------------------------------------------------


def _solve_exact_assignment(
    job_costs: list[dict[int, int]],
    caps: list[int],
    horizon: int,
) -> list[int]:
    """Exact minimum-cost assignment via Reverse-Pull Johnson-Potential SSP.

    Starts all jobs at overflow node `horizon` and pulls at most `sum(caps)` highest-value
    augmenting paths into day nodes `0..horizon-1`. Guaranteed 100% exact global minimum
    and O(sum(caps) * H^2) — ~5-10x faster when N_jobs >> sum(caps).
    """
    n_jobs = len(job_costs)
    n_nodes = horizon + 1
    if n_jobs == 0 or sum(caps) == 0:
        return [horizon] * n_jobs

    cap = list(caps) + [n_jobs + 10]
    count = [0] * n_nodes
    count[horizon] = n_jobs
    assign = [horizon] * n_jobs

    heaps: list[list[list[tuple[int, int]]]] = [
        [[] for _ in range(n_nodes)] for _ in range(n_nodes)
    ]
    h_heaps = heaps[horizon]
    max_saving = [0] * horizon

    for j, cmap in enumerate(job_costs):
        ch = cmap[horizon]
        for t, ct in cmap.items():
            if t != horizon:
                diff = ct - ch  # negative when scheduling on day t saves cost
                h_heaps[t].append((diff, j))
                sav = -diff
                if sav > max_saving[t]:
                    max_saving[t] = sav

    for t in range(horizon):
        if h_heaps[t]:
            heapq.heapify(h_heaps[t])

    # Initial Johnson potentials: pi[horizon] = 0, pi[t] = -max_saving[t] <= 0
    # Reduced cost of (horizon -> t) = (ct - ch) + 0 - (-max_saving[t]) = max_saving[t] - (ch - ct) >= 0
    pi = [-s for s in max_saving] + [0]
    INF = 10**18
    total_cap = sum(caps)

    for _ in range(total_cap):
        # Full single-source Dijkstra from `horizon` on n_nodes (only ~15 nodes!)
        dist = [INF] * n_nodes
        prev_node = [-1] * n_nodes
        prev_job = [-1] * n_nodes
        dist[horizon] = 0
        # Simple O(V^2) Dijkstra without heap overhead is even faster for V <= 20!
        visited = [False] * n_nodes
        for _step in range(n_nodes):
            u = -1
            best_d = INF
            for node in range(n_nodes):
                if not visited[node] and dist[node] < best_d:
                    best_d = dist[node]
                    u = node
            if u == -1:
                break
            visited[u] = True
            row_heaps = heaps[u]
            pi_u = pi[u]
            for v in range(n_nodes):
                if visited[v]:
                    continue
                hv = row_heaps[v]
                while hv and assign[hv[0][1]] != u:
                    heapq.heappop(hv)
                if not hv:
                    continue
                raw_w, j_cand = hv[0]
                nd = best_d + raw_w + pi_u - pi[v]
                if nd < dist[v]:
                    dist[v] = nd
                    prev_node[v] = u
                    prev_job[v] = j_cand

        # Find best underloaded sink v < horizon minimizing TRUE path cost: dist[v] + pi[v] - pi[horizon]
        target = -1
        best_true = 0  # strictly < 0 required to improve objective
        pi_h = pi[horizon]
        for v in range(horizon):
            if count[v] < cap[v] and dist[v] < INF:
                true_c = dist[v] + pi[v] - pi_h
                if true_c < best_true:
                    best_true = true_c
                    target = v

        if target == -1:
            break

        # Update Johnson potentials for all reachable nodes
        for w in range(n_nodes):
            if dist[w] < INF:
                pi[w] += dist[w]

        # Reconstruct augmenting path horizon -> ... -> target and move jobs
        cur = target
        path_edges: list[tuple[int, int, int]] = []
        while cur != horizon:
            p = prev_node[cur]
            path_edges.append((p, cur, prev_job[cur]))
            cur = p

        count[horizon] -= 1
        count[target] += 1
        for _u, v, j_move in path_edges:
            assign[j_move] = v
            cmap = job_costs[j_move]
            cv = cmap[v]
            v_heaps = heaps[v]
            for z, cz in cmap.items():
                if z != v:
                    heapq.heappush(v_heaps[z], (cz - cv, j_move))

    return assign


def _rule4_fill_fast(
    ctx: FastDayContext,
    upgrades: list[dict[str, str]],
    chosen: set[tuple[str, str]],
    slots: int,
    deployments: dict[str, dict[str, Any]],
    open_by_pair: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    if len(upgrades) >= slots:
        return
    dow = ctx.day % 7
    fallback: list[tuple[float, str, str, str]] = []
    for (dep_id, pkg), exps in open_by_pair.items():
        if (dep_id, pkg) in chosen:
            continue
        dep = deployments.get(dep_id)
        if dep is None or dow not in dep["windows"]:
            continue
        running = dep["packages"].get(pkg)
        if running is None:
            continue
        next_dt = _next_window_day(ctx.day, dep["windows"]) - ctx.day
        best_v, gain, _delta = ctx.best_target(
            dep["criticality"], pkg, running, exps, min(ctx.horizon, next_dt)
        )
        if best_v is not None:
            fallback.append((-gain, dep_id, pkg, best_v))
    fallback.sort()
    for _neg, dep_id, pkg, vs in fallback:
        if len(upgrades) >= slots:
            break
        if (dep_id, pkg) not in chosen:
            chosen.add((dep_id, pkg))
            upgrades.append({"deployment_id": dep_id, "package": pkg, "version": vs})


def _preventive_candidates_fast(
    ctx: FastDayContext,
    deployments: dict[str, dict[str, Any]],
    chosen: set[tuple[str, str]],
    open_by_pair: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    mode: str = "smart",
    skip_pending_fix_pkgs: bool = True,
) -> list[tuple[float, str, str, str, int]]:
    day = ctx.day
    dow = day % 7

    pkg_installs: dict[str, int] = {}
    total_installs = 0
    for dep in deployments.values():
        for pkg in dep["packages"]:
            pkg_installs[pkg] = pkg_installs.get(pkg, 0) + 1
            total_installs += 1

    total_advs = len(ctx.advisories)
    fleet_adv_rate = max(1.0, total_advs / max(1.0, float(day + 1))) if total_advs > 0 else 4.0

    pending_fix_pkgs: set[str] = set()
    if skip_pending_fix_pkgs:
        for pkg, padvs in ctx.pkg_advs.items():
            rels = ctx.sorted_rels.get(pkg)
            max_rel = rels[-1][0] if rels else None
            for _aid, _adv, pr in padvs:
                for _intro, fixed in pr:
                    if fixed is not None and (max_rel is None or fixed > max_rel):
                        pending_fix_pkgs.add(pkg)
                        break

    pkg_safe_latest: dict[str, tuple[int, tuple[int, int, int], str, int]] = {}
    pkg_ver_idx: dict[str, dict[str, int]] = {}
    for pkg, rels in ctx.sorted_rels.items():
        if len(rels) < 2 or pkg in pending_fix_pkgs:
            continue
        vhits = ctx.pkg_version_hits(pkg)
        L = len(vhits)
        for idx in range(L - 1, 0, -1):
            vt, vs, hits = vhits[idx]
            if not hits:
                pkg_safe_latest[pkg] = (idx, vt, vs, L)
                pkg_ver_idx[pkg] = {v_s: i for i, (_vt, v_s, _h) in enumerate(vhits)}
                break

    n_pkgs = max(1, len(ctx.sorted_rels))
    prior_strength = 8.0
    pkg_rate: dict[str, float] = {}
    for pkg in pkg_safe_latest:
        obs_adv = len(ctx.pkg_advs.get(pkg, ()))
        prior_share = (pkg_installs[pkg] / total_installs) if (total_installs > 0 and pkg in pkg_installs) else (1.0 / n_pkgs)
        share = (obs_adv + prior_strength * prior_share) / (total_advs + prior_strength)
        pkg_rate[pkg] = fleet_adv_rate * share

    if ctx.advisories:
        avg_sev = (sum(a["severity"] for a in ctx.advisories.values()) + 650.0) / (len(ctx.advisories) + 10.0)
    else:
        avg_sev = 65.0

    cands: list[tuple[float, str, str, str, int]] = []
    for dep_id, dep in deployments.items():
        if dow not in dep["windows"]:
            continue
        crit = dep["criticality"]
        next_win = _next_window_day(day, dep["windows"])
        gap = next_win - day
        ewait = _expected_wait_days(dep["windows"])
        for pkg, running in dep["packages"].items():
            pair = (dep_id, pkg)
            if pair in chosen or pair in open_by_pair:
                continue
            safe_info = pkg_safe_latest.get(pkg)
            if safe_info is None:
                continue
            safe_idx, safe_vt, safe_vs, L = safe_info
            run_v = parse_version(running)
            if safe_vt <= run_v:
                continue

            run_idx = pkg_ver_idx[pkg].get(running, 0)
            behind = safe_idx - run_idx
            rate_p = pkg_rate[pkg]

            if mode == "naive":
                val = crit * (behind / max(1, L - 1)) * gap * rate_p * avg_sev * 2.0
            elif mode == "smart":
                staleness_prob = min(0.65, 0.18 + 0.45 * (behind / max(1, L - 1)))
                imm_wait_days = 0.5 * gap * (gap - 1) + 0.15 * gap
                tail_days = 2.0 * ewait
                val = crit * avg_sev * 1.35 * rate_p * staleness_prob * (imm_wait_days + tail_days)
            elif mode == "surface":
                if L >= 3:
                    denom = L - 2
                    k = run_idx
                    p1_run = sum((L - 1 - k) / (L - 1 - i) for i in range(min(k + 1, denom))) / denom
                    p1_safe = (
                        sum((L - 1 - safe_idx) / (L - 1 - i) for i in range(min(safe_idx + 1, denom))) / denom
                        if safe_idx < L - 1
                        else 0.0
                    )
                    p2_run = min(k + 1, denom) / denom
                    p2_safe = min(safe_idx + 1, denom) / denom
                else:
                    p1_run, p1_safe, p2_run, p2_safe = 0.5, 0.0, 1.0, 1.0
                delta_p1 = max(0.0, p1_run - p1_safe)
                delta_p2 = p2_safe - p2_run
                imm_c1 = 0.5 * gap * (gap - 1)
                ongoing_c1 = 10.0 * ewait
                c2_penalty = 10.0 * (2.0 + ewait)
                net_days = 0.70 * delta_p1 * (imm_c1 + ongoing_c1) - 0.30 * delta_p2 * c2_penalty
                if net_days <= 0.0:
                    continue
                val = crit * avg_sev * 1.45 * rate_p * net_days
            else:
                raise ValueError(mode)

            if val > 0.0:
                cands.append((val, dep_id, pkg, safe_vs, next_win))

    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    return cands


# ---------------------------------------------------------------------------
# Competing Hypothesis Planners (Fast)
# ---------------------------------------------------------------------------


def make_h1_planner(*, bayesian: bool = False) -> PlannerFn:
    def plan(day, slots, deployments, releases, advisories, open_exposures, history=None):
        del history
        if slots <= 0 or not open_exposures:
            return []
        dow = day % 7
        tau = _estimate_tau(advisories) if bayesian else 10.0
        ctx = FastDayContext(day, 8, releases, advisories, bayesian=bayesian, tau=tau)

        open_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in open_exposures:
            open_by_pair.setdefault((e["deployment_id"], e["package"]), []).append(e)

        scored: list[tuple[float, str, str, str]] = []
        for (dep_id, pkg), exps in open_by_pair.items():
            dep = deployments.get(dep_id)
            if dep is None or dow not in dep["windows"]:
                continue
            running = dep["packages"].get(pkg)
            if running is None:
                continue
            gap = _next_window_day(day, dep["windows"]) - day
            best_v, gain, _delta = ctx.best_target(dep["criticality"], pkg, running, exps, gap)
            if best_v is not None and gain > 0.0:
                scored.append((-gain, dep_id, pkg, best_v))

        scored.sort()
        upgrades: list[dict[str, str]] = []
        chosen: set[tuple[str, str]] = set()
        for _neg, dep_id, pkg, vs in scored[:slots]:
            chosen.add((dep_id, pkg))
            upgrades.append({"deployment_id": dep_id, "package": pkg, "version": vs})
        _rule4_fill_fast(ctx, upgrades, chosen, slots, deployments, open_by_pair)
        return upgrades

    return plan


def make_h2_planner(*, horizon: int = 14, alpha: float = 0.80, bayesian: bool = True) -> PlannerFn:
    def plan(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0 or not open_exposures:
            return []
        tau = _estimate_tau(advisories) if bayesian else 10.0
        ctx = FastDayContext(day, horizon, releases, advisories, bayesian=bayesian, tau=tau)
        caps = _estimate_future_slots(day, slots, history, horizon, alpha)

        open_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in open_exposures:
            open_by_pair.setdefault((e["deployment_id"], e["package"]), []).append(e)

        jobs: list[tuple[str, str, str, list[tuple[int, float]]]] = []
        for (dep_id, pkg), exps in sorted(open_by_pair.items()):
            dep = deployments.get(dep_id)
            if dep is None:
                continue
            running = dep["packages"].get(pkg)
            if running is None:
                continue
            wset = set(dep["windows"])
            feas = [dt for dt in range(horizon) if (day + dt) % 7 in wset]
            if not feas:
                continue
            best_v, gain, delta_items = ctx.best_target(dep["criticality"], pkg, running, exps, horizon)
            if best_v is None or gain <= 0.0:
                continue
            daily = ctx.daily_delta_series(dep["criticality"], delta_items)
            prefix = [0.0] * (horizon + 1)
            for dt in range(horizon):
                prefix[dt + 1] = prefix[dt] + daily[dt]
            tail = max(0.0, daily[-1]) * max(1.0, 7.0 / max(1, len(wset)))
            opts = [(t, prefix[t]) for t in feas] + [(horizon, prefix[horizon] + tail)]
            jobs.append((dep_id, pkg, best_v, opts))

        lam = [0.0] * (horizon + 1)
        for it in range(15):
            loads = [0] * (horizon + 1)
            for _dep_id, _pkg, _bv, opts in jobs:
                best_t = horizon
                best_v_c = 1e30
                for t, c in opts:
                    vc = c + lam[t]
                    if vc < best_v_c:
                        best_v_c = vc
                        best_t = t
                loads[best_t] += 1
            step = 200.0 / (it + 1)
            for t in range(horizon):
                lam[t] = max(0.0, lam[t] + step * (loads[t] - caps[t]))

        scored: list[tuple[float, str, str, str]] = []
        for dep_id, pkg, best_v, opts in jobs:
            if opts[0][0] != 0:
                continue
            margin = min(c + lam[t] for t, c in opts[1:]) - opts[0][1]
            scored.append((-margin, dep_id, pkg, best_v))
        scored.sort()
        upgrades: list[dict[str, str]] = []
        chosen: set[tuple[str, str]] = set()
        for _neg, dep_id, pkg, vs in scored[:slots]:
            chosen.add((dep_id, pkg))
            upgrades.append({"deployment_id": dep_id, "package": pkg, "version": vs})
        _rule4_fill_fast(ctx, upgrades, chosen, slots, deployments, open_by_pair)
        return upgrades

    return plan


def make_h4_h5_planner(
    *,
    horizon: int = 14,
    alpha: float = 0.75,
    bayesian: bool = True,
    preventive: str = "none",
    pending_wave: bool = False,
    prev_scale: float = 1.0,
    tail_mult: float = 1.0,
) -> PlannerFn:
    def plan(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        tau = _estimate_tau(advisories) if bayesian else 10.0
        ctx = FastDayContext(day, horizon, releases, advisories, bayesian=bayesian, tau=tau)
        caps = _estimate_future_slots(day, slots, history, horizon, alpha)

        open_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in open_exposures:
            open_by_pair.setdefault((e["deployment_id"], e["package"]), []).append(e)

        job_meta: list[tuple[str, str, str]] = []
        job_costs: list[dict[int, int]] = []
        SCALE = 100

        for (dep_id, pkg), exps in sorted(open_by_pair.items()):
            dep = deployments.get(dep_id)
            if dep is None:
                continue
            running = dep["packages"].get(pkg)
            if running is None:
                continue
            wset = set(dep["windows"])
            feas = [dt for dt in range(horizon) if (day + dt) % 7 in wset]
            if not feas:
                continue

            best_v, gain, delta_items = ctx.best_target(dep["criticality"], pkg, running, exps, horizon)
            if best_v is not None and gain > 0.0:
                daily = ctx.daily_delta_series(dep["criticality"], delta_items)
                prefix = [0.0] * (horizon + 1)
                for dt in range(horizon):
                    prefix[dt + 1] = prefix[dt] + daily[dt]
                avg_gap = max(1.0, 7.0 / max(1, len(wset)))
                tail = max(0.0, daily[-1]) * avg_gap * tail_mult
                cmap: dict[int, int] = {horizon: int(round((prefix[horizon] + tail) * SCALE))}
                for t in feas:
                    cmap[t] = int(round(prefix[t] * SCALE))
                job_meta.append((dep_id, pkg, best_v))
                job_costs.append(cmap)
            elif pending_wave:
                rels = ctx.sorted_rels.get(pkg)
                if not rels:
                    continue
                max_rel_v = rels[-1][0]
                pending_items: list[tuple[str, int, int]] = []
                for e in exps:
                    aid = e["advisory_id"]
                    adv = advisories.get(aid)
                    if adv is None:
                        continue
                    if any(r["fixed"] is not None and parse_version(r["fixed"]) > max_rel_v for r in adv["ranges"]):
                        pending_items.append((aid, e["fix_by"], 1))
                if pending_items:
                    p_feas = [dt for dt in feas if dt >= 2]
                    if p_feas:
                        daily = ctx.daily_delta_series(dep["criticality"], pending_items)
                        prefix = [0.0] * (horizon + 1)
                        for dt in range(horizon):
                            prefix[dt + 1] = prefix[dt] + daily[dt]
                        avg_gap = max(1.0, 7.0 / max(1, len(wset)))
                        tail = max(0.0, daily[-1]) * avg_gap * tail_mult
                        cmap = {horizon: int(round((prefix[horizon] + tail) * SCALE))}
                        for t in p_feas:
                            cmap[t] = int(round(prefix[t] * SCALE))
                        job_meta.append((dep_id, pkg, ""))
                        job_costs.append(cmap)

        if preventive in ("joint_smart", "joint_surface"):
            pmode = "smart" if preventive == "joint_smart" else "surface"
            prev_cands = _preventive_candidates_fast(
                ctx, deployments, set(), open_by_pair, mode=pmode, skip_pending_fix_pkgs=True
            )
            for val, dep_id, pkg, safe_vs, next_win in prev_cands[: slots + 10]:
                v_scaled = int(round(val * prev_scale * SCALE))
                if v_scaled <= 0:
                    continue
                dt_next = next_win - day
                cmap = {0: -v_scaled, horizon: 0}
                if dt_next < horizon:
                    gap = dt_next
                    ewait = _expected_wait_days(deployments[dep_id]["windows"])
                    imm_share = (0.5 * gap * (gap - 1)) / max(1e-6, 0.5 * gap * (gap - 1) + 10.0 * ewait)
                    rem_val = int(round(v_scaled * max(0.0, 1.0 - imm_share) * 0.85))
                    cmap[dt_next] = -rem_val
                job_meta.append((dep_id, pkg, safe_vs))
                job_costs.append(cmap)

        assign = _solve_exact_assignment(job_costs, caps, horizon)
        upgrades: list[dict[str, str]] = []
        chosen: set[tuple[str, str]] = set()
        for j, t in enumerate(assign):
            if t == 0:
                dep_id, pkg, target_v = job_meta[j]
                if not target_v:
                    continue
                pair = (dep_id, pkg)
                if pair not in chosen and len(upgrades) < slots:
                    chosen.add(pair)
                    upgrades.append({"deployment_id": dep_id, "package": pkg, "version": target_v})

        _rule4_fill_fast(ctx, upgrades, chosen, slots, deployments, open_by_pair)

        if len(upgrades) < slots and preventive != "none":
            if preventive == "surplus_naive":
                pmode, skip_pf = "naive", False
            elif preventive in ("surplus_smart", "joint_smart"):
                pmode, skip_pf = "smart", True
            else:
                pmode, skip_pf = "surface", True
            prev_cands = _preventive_candidates_fast(
                ctx, deployments, chosen, open_by_pair, mode=pmode, skip_pending_fix_pkgs=skip_pf
            )
            for _val, dep_id, pkg, safe_vs, _nw in prev_cands:
                if len(upgrades) >= slots:
                    break
                pair = (dep_id, pkg)
                if pair not in chosen:
                    chosen.add(pair)
                    upgrades.append({"deployment_id": dep_id, "package": pkg, "version": safe_vs})

        return upgrades

    return plan


# ---------------------------------------------------------------------------
# Benchmark Profiles & Runners
# ---------------------------------------------------------------------------


def build_profiles(quick: bool = False) -> list[tuple[str, list[dict[str, Any]]]]:
    def_seeds = range(101, 104 if quick else 111)
    lrg_seeds = range(201, 202 if quick else 204)
    hcg_seeds = range(301, 303 if quick else 306)
    sps_seeds = range(401, 403 if quick else 406)
    scr_seeds = range(501, 503 if quick else 506)

    profiles: list[tuple[str, list[dict[str, Any]]]] = []
    profiles.append(
        (
            "Default",
            [
                world_1.make_quarter(s, deployments=200, teams=8, packages=60, advisories=400, days=90)
                for s in def_seeds
            ],
        )
    )
    lrg_kw = world_1.largest()
    profiles.append(("Largest", [world_1.make_quarter(s, **lrg_kw) for s in lrg_seeds]))
    profiles.append(
        (
            "High-Congestion",
            [
                world_1.make_quarter(s, deployments=300, teams=10, packages=60, advisories=600, days=90)
                for s in hcg_seeds
            ],
        )
    )
    profiles.append(
        (
            "Sparse/Surplus",
            [
                world_1.make_quarter(s, deployments=100, teams=6, packages=50, advisories=150, days=90)
                for s in sps_seeds
            ],
        )
    )
    scarce_quarters = []
    for s in scr_seeds:
        q = world_1.make_quarter(s, deployments=200, teams=8, packages=60, advisories=400, days=90)
        for ev in q["days"]:
            ev["slots"] = 12 if ev["day"] % 7 < 5 else 4
        scarce_quarters.append(q)
    profiles.append(("Scarce-Capacity", scarce_quarters))
    return profiles


def run_quarter(quarter: dict[str, Any], planner_fn: PlannerFn) -> tuple[int, list[float]]:
    """Run one quarter through official world_1.World + world_1.audit."""
    svc = LocalService(planner_fn)
    w = world_1.World(quarter, svc, stage=1)
    w.play()
    world_1.audit(w)
    return w.result.loss, svc.plan_times_ms


def run_bottleneck_counterexample(planner_fn: PlannerFn) -> tuple[int, list[str]]:
    deployments = {
        "d_daily_1": {"deployment_id": "d_daily_1", "team_id": "t1", "criticality": 5, "windows": [0, 1, 2, 3, 4, 5, 6], "packages": {"libx": "1.0.0"}, "last_scan_day": 4},
        "d_daily_2": {"deployment_id": "d_daily_2", "team_id": "t1", "criticality": 5, "windows": [0, 1, 2, 3, 4, 5, 6], "packages": {"libx": "1.0.0"}, "last_scan_day": 4},
        "d_daily_3": {"deployment_id": "d_daily_3", "team_id": "t1", "criticality": 5, "windows": [0, 1, 2, 3, 4, 5, 6], "packages": {"libx": "1.0.0"}, "last_scan_day": 4},
        "d_daily_4": {"deployment_id": "d_daily_4", "team_id": "t1", "criticality": 5, "windows": [0, 1, 2, 3, 4, 5, 6], "packages": {"libx": "1.0.0"}, "last_scan_day": 4},
        "d_weekly": {"deployment_id": "d_weekly", "team_id": "t1", "criticality": 1, "windows": [4], "packages": {"libx": "1.0.0"}, "last_scan_day": 4},
    }
    releases = {"libx": ["1.0.0", "1.2.0"]}
    advisories = {
        "ADV-BOTTLENECK": {
            "advisory_id": "ADV-BOTTLENECK",
            "package": "libx",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
            "severity": 90,
            "likelihood": 0,
            "published_day": 4,
            "exploited_day": None,
        }
    }
    slot_schedule = {4: 2, 5: 1, 6: 1, 7: 1, 8: 0, 9: 0, 10: 0, 11: 1}
    past = [(0, 1), (1, 1), (2, 1), (3, 1), (5, 1), (6, 1)]
    running = {d: dict(row["packages"]) for d, row in deployments.items()}
    total_loss = 0
    day4_deps: list[str] = []
    for d in range(4, 12):
        deps_snap = {did: {**row, "packages": dict(running[did])} for did, row in deployments.items()}
        open_exps = [
            {
                "deployment_id": did,
                "advisory_id": "ADV-BOTTLENECK",
                "package": "libx",
                "version": running[did]["libx"],
                "opened_day": 4,
                "fix_by": 11,
                "exploited": False,
                "overdue": False,
            }
            for did in sorted(deps_snap)
            if running[did]["libx"] == "1.0.0"
        ]
        s = slot_schedule[d]
        upgrades = planner_fn(d, s, deps_snap, releases, advisories, open_exps, {"past_plan_slots": list(past)})
        if d == 4:
            day4_deps = sorted(u["deployment_id"] for u in upgrades)
        for u in upgrades:
            running[u["deployment_id"]][u["package"]] = u["version"]
        for did, pkgs in running.items():
            if pkgs["libx"] == "1.0.0":
                total_loss += deployments[did]["criticality"] * 90 * (5 if d > 11 else 1)
    return total_loss, day4_deps


def _build_candidate_fn(spec_name: str) -> PlannerFn:
    if spec_name == "Control":
        return prod_planner.baseline_starting_policy
    if spec_name == "H1-myopic":
        return make_h1_planner(bayesian=False)
    if spec_name == "H1-bayes":
        return make_h1_planner(bayesian=True)
    if spec_name == "H2-shadow":
        return make_h2_planner(horizon=14, alpha=0.80, bayesian=True)
    if spec_name == "H4-reac":
        return make_h4_h5_planner(horizon=14, alpha=0.75, bayesian=True, preventive="none")
    if spec_name == "H4+H3-naive":
        return make_h4_h5_planner(horizon=14, alpha=0.75, bayesian=True, preventive="surplus_naive")
    if spec_name == "H4+H3-surf":
        return make_h4_h5_planner(horizon=14, alpha=0.75, bayesian=True, preventive="surplus_surface")
    if spec_name == "H5-wave":
        return make_h4_h5_planner(horizon=14, alpha=0.75, bayesian=True, preventive="joint_surface", pending_wave=True)
    if spec_name == "Prod(build_plan)":
        return prod_planner.build_plan
    raise ValueError(f"Unknown candidate spec: {spec_name}")


def _eval_candidate_worker(
    args: tuple[str, list[tuple[str, list[dict[str, Any]]]], dict[str, list[int]]]
) -> tuple[str, list[float], float, int]:
    cname, profiles, control_losses = args
    fn = _build_candidate_fn(cname)
    scores_by_prof: list[float] = []
    for pname, quarters in profiles:
        q_scores = []
        for idx, q in enumerate(quarters):
            loss, _times, _ = fast_run_quarter(q, fn)
            q_scores.append(held.quarter_score(loss, control_losses[pname][idx]))
        scores_by_prof.append(sum(q_scores) / len(q_scores))
    overall_mean = sum(scores_by_prof) / len(scores_by_prof)
    bn_loss, _ = run_bottleneck_counterexample(fn)
    return cname, scores_by_prof, overall_mean, bn_loss


def main() -> None:
    import concurrent.futures

    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast subset of seeds for rapid ablation")
    ap.add_argument("--audit", action="store_true", help="Run official world_1.World + audit across all 5 profiles")
    ap.add_argument("--production-only", action="store_true", help="Benchmark only Control vs build_plan")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes for score table")
    args = ap.parse_args()

    profiles = build_profiles(quick=args.quick)

    if args.audit:
        print("=== Official world_1.World + world_1.audit Verification (1 seed per profile) ===", flush=True)
        for pname, quarters in profiles:
            q0 = quarters[0]
            l_fast, _, _ = fast_run_quarter(q0, prod_planner.build_plan)
            l_real, _ = run_quarter(q0, prod_planner.build_plan)
            assert l_fast == l_real, f"{pname}: fast_run_quarter mismatch {l_fast} != {l_real}"
            print(f"  [AUDIT OK] {pname:<16s}: loss={l_real:>12d} (bit-identical, 0 audit errors)", flush=True)

    if args.production_only:
        cand_names = ["Control", "Prod(build_plan)"]
    else:
        cand_names = [
            "Control",
            "H1-myopic",
            "H1-bayes",
            "H2-shadow",
            "H4-reac",
            "H4+H3-naive",
            "H4+H3-surf",
            "H5-wave",
            "Prod(build_plan)",
        ]

    control_losses: dict[str, list[int]] = {}
    for pname, quarters in profiles:
        control_losses[pname] = [fast_run_quarter(q, prod_planner.baseline_starting_policy)[0] for q in quarters]

    pnames = [p for p, _ in profiles]
    header = f"{'Candidate':<17} | " + " | ".join(f"{p:>15}" for p in pnames) + " |  Mean  | Bottleneck"
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)

    work_items = [(cname, profiles, control_losses) for cname in cand_names]
    if args.workers > 1 and len(work_items) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_eval_candidate_worker, work_items))
    else:
        results = [_eval_candidate_worker(item) for item in work_items]

    for cname, scores_by_prof, overall_mean, bn_loss in results:
        cols = " | ".join(f"{sc:15.2f}" for sc in scores_by_prof)
        print(f"{cname:<17} | {cols} | {overall_mean:6.2f} | {bn_loss}", flush=True)

    # Measure clean single-threaded production latency across ALL 5 profiles!
    print("\n=== Single-Threaded Production `build_plan` Latency (ms) Across All 5 Profiles ===", flush=True)
    print(f"{'Profile':<17} | {'Calls':>5} | {'p50 ms':>7} | {'p95 ms':>7} | {'p99 ms':>7} | {'max ms':>7}", flush=True)
    print("-" * 66, flush=True)
    for pname, quarters in profiles:
        times: list[float] = []
        for q in quarters:
            _loss, ts, _ = fast_run_quarter(q, prod_planner.build_plan)
            times.extend(ts)
        times.sort()
        n = len(times)
        p50 = times[n // 2]
        p95 = times[min(n - 1, int(n * 0.95))]
        p99 = times[min(n - 1, int(n * 0.99))]
        mx = times[-1]
        print(f"{pname:<17} | {n:5d} | {p50:7.2f} | {p95:7.2f} | {p99:7.2f} | {mx:7.2f}", flush=True)


if __name__ == "__main__":
    main()
