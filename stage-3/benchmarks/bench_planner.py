"""Reproducible multi-profile, fresh-seed benchmark & ablation harness for Stage 3 Exposure planner.

Benchmarks strictly on fresh synthetic seeds across ALL 3 official `world_3.PROFILES`:
  1. standard  : regular dependency graph + catch-up releases
  2. shared    : 5 bundle waves (library+api+worker) with shared cohort maintenance windows
  3. staggered : 5 bundle waves with staggered maintenance windows across days of the week
PLUS `world_3.largest(profile)` (300 deps, 20 teams, ~100 pkgs, ~600 advs, 180 days) loss & latency.

Compares:
  - C0: Exact Stage 3 "A starting policy" (Control baseline)
  - H1: Myopic Bundle Greedy (today weight / marginal slots + fleet sharing + piggybacking + Rule 4)
  - H2: Rolling-Horizon Opportunity-Cost + Submodular Shared-Bundle Solver
  - H3: Version-Aligned Pareto Closure + Hypergraph Budget-Split Knapsack
  - H4: Action-Hypergraph + Cohort-Amortized Exact Budget-Split Solver (Reviewer Challenger)

Every single trial runs through the official `world_3.World` simulator and `world_3.audit`
to guarantee 0 invariant / audit errors across every profile.
"""
from __future__ import annotations

import argparse
import bisect
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import heapq
import json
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
import world_2  # type: ignore  # noqa: E402
import world_3  # type: ignore  # noqa: E402
import planner as P  # type: ignore  # noqa: E402

PlannerFn = Callable[
    [
        int,
        int,
        dict[str, dict[str, Any]],
        dict[tuple[str, str], list[str]],
        dict[str, dict[str, Any]],
        list[dict[str, Any]],
        dict[str, Any] | None,
    ],
    list[dict[str, str]],
]


# ---------------------------------------------------------------------------
# In-memory Stage 3 service compatible with world_3.World & world_3.audit
# ---------------------------------------------------------------------------


class LocalService3:
    """Exact in-memory Stage 3 service passing world_3.World + world_3.audit."""

    def __init__(self, planner_fn: PlannerFn):
        self.planner_fn = planner_fn
        self.plan_times_ms: list[float] = []
        self.reset_state()

    def reset_state(self) -> None:
        self.deployments: dict[str, dict[str, Any]] = {}
        self.all_releases: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]] = {}
        self.release_requires: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self.req_by_ord: dict[tuple[str, str, tuple[Any, ...]], list[tuple[str, dict[str, Any]]]] = {}
        self.yanked_ords: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
        self.yanked_strings: dict[tuple[str, str], list[str]] = {}
        self.active_releases: dict[tuple[str, str], list[str]] = {}
        self.advisories: dict[str, dict[str, Any]] = {}
        self.adv_by_pkg: dict[tuple[str, str], list[str]] = {}
        self.open_exposures: dict[str, dict[str, dict[str, Any]]] = {}
        self.past_plan_slots: list[tuple[int, int]] = []
        self.accepted_day: int = 0
        self.day_exposures: dict[int, list[dict[str, Any]]] = {}
        self.day_summary: dict[int, dict[str, Any]] = {}
        self.day_deployments: dict[int, dict[str, dict[str, Any]]] = {}
        self._via_cache: dict[str, dict[str, list[str]]] = {}
        self._rows_cache: tuple[int, list[dict[str, Any]]] | None = None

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
                "freezes": [],
            }
            self.open_exposures[dep_id] = {}

    def _rebuild_active(self, key: tuple[str, str]) -> None:
        yords = self.yanked_ords.get(key, set())
        self.active_releases[key] = [
            v_str for v_ord, v_str in self.all_releases.get(key, ()) if v_ord not in yords
        ]

    def _needs_fn(self, key_str: str, ver: str) -> list[tuple[str, dict[str, Any]]]:
        eco, pkg = key_str.split("/")
        return self.req_by_ord.get((eco, pkg, world_2.order(eco, ver)), [])

    def _via_for_dep(self, dep_id: str) -> dict[str, list[str]]:
        cached = self._via_cache.get(dep_id)
        if cached is not None:
            return cached
        dep = self.deployments[dep_id]
        running = {f"{eco}/{pkg}": ver for (eco, pkg), ver in dep["packages"].items()}
        via = world_3.tops(running, self._needs_fn)
        self._via_cache[dep_id] = via
        return via

    def _recompute_dep_exposures(self, dep_id: str, day: int) -> None:
        dep = self.deployments[dep_id]
        pkgs = dep["packages"]
        holding: dict[str, tuple[tuple[str, str], str]] = {}
        for key, ver in pkgs.items():
            eco = key[0]
            for adv_id in self.adv_by_pkg.get(key, ()):
                if world_2.inside(eco, ver, self.advisories[adv_id]["ranges"]):
                    holding[adv_id] = (key, ver)
        held_map = self.open_exposures[dep_id]
        for adv_id in [a for a in held_map if a not in holding]:
            del held_map[adv_id]
        for adv_id, (key, ver) in holding.items():
            if adv_id in held_map:
                held_map[adv_id]["version"] = ver
            else:
                sev = self.advisories[adv_id]["severity"]
                held_map[adv_id] = {
                    "deployment_id": dep_id,
                    "advisory_id": adv_id,
                    "ecosystem": key[0],
                    "package": key[1],
                    "version": ver,
                    "opened_day": day,
                    "fix_by": world_2.fix_by(day, sev),
                }

    def _build_exposure_rows(self, as_of_day: int) -> list[dict[str, Any]]:
        if self._rows_cache is not None and self._rows_cache[0] == as_of_day:
            return self._rows_cache[1]
        rows: list[dict[str, Any]] = []
        for dep_id in sorted(self.open_exposures):
            held_map = self.open_exposures[dep_id]
            if not held_map:
                continue
            via_map = self._via_for_dep(dep_id)
            for adv_id in sorted(held_map):
                e = held_map[adv_id]
                adv = self.advisories[adv_id]
                rows.append(
                    {
                        "deployment_id": dep_id,
                        "advisory_id": adv_id,
                        "ecosystem": e["ecosystem"],
                        "package": e["package"],
                        "version": e["version"],
                        "opened_day": e["opened_day"],
                        "fix_by": e["fix_by"],
                        "exploited": adv["exploited_day"] is not None and adv["exploited_day"] <= as_of_day,
                        "overdue": as_of_day > e["fix_by"],
                        "via": list(via_map.get(f"{e['ecosystem']}/{e['package']}", [])),
                    }
                )
        self._rows_cache = (as_of_day, rows)
        return rows

    def _dep_response(self, dep_id: str) -> dict[str, Any]:
        dep = self.deployments[dep_id]
        return {
            "deployment_id": dep["deployment_id"],
            "team_id": dep["team_id"],
            "criticality": dep["criticality"],
            "windows": list(dep["windows"]),
            "packages": [
                {"ecosystem": k[0], "package": k[1], "version": v}
                for k, v in sorted(dep["packages"].items())
            ],
            "last_scan_day": dep["last_scan_day"],
        }

    def _compute_summary(self, as_of_day: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
        risk = 0
        overdue = 0
        exploited_open = 0
        for r in rows:
            if r["overdue"]:
                overdue += 1
            if r["exploited"]:
                exploited_open += 1
            dep = self.deployments[r["deployment_id"]]
            adv = self.advisories[r["advisory_id"]]
            risk += world_2.weight(
                dep["criticality"],
                adv["severity"],
                as_of_day if r["exploited"] else None,
                as_of_day,
                r["fix_by"],
            )
        return {
            "day": as_of_day,
            "open_exposures": len(rows),
            "overdue": overdue,
            "exploited_open": exploited_open,
            "risk": risk,
        }

    def _save_snapshot(self, day: int, rows: list[dict[str, Any]] | None = None) -> None:
        if rows is None:
            rows = self._build_exposure_rows(day)
        self.day_exposures[day] = rows
        self.day_summary[day] = self._compute_summary(day, rows)
        self.day_deployments[day] = {
            dep_id: self._dep_response(dep_id) for dep_id in self.deployments
        }

    def post(self, path: str, token: str, body: dict[str, Any], key: str) -> tuple[int, dict[str, Any]]:
        del token, key
        day = body["day"]
        if path not in ("/plans", "/tokens", "/freezes", "/yanks"):
            self._rows_cache = None

        if path == "/releases":
            eco = body.get("ecosystem", "plain")
            pkg = body["package"]
            ver = body["version"]
            reqs = body.get("requires", [])
            pkey = (eco, pkg)
            v_ord = world_2.order(eco, ver)
            rels = self.all_releases.setdefault(pkey, [])
            if not any(o == v_ord for o, _ in rels):
                rels.append((v_ord, ver))
                rels.sort(key=lambda x: x[0])
                self._rebuild_active(pkey)
                self.release_requires[(eco, pkg, ver)] = [
                    {"package": r["package"], "range": dict(r["range"])} for r in reqs
                ]
                self.req_by_ord[(eco, pkg, v_ord)] = [
                    (f"{eco}/{r['package']}", dict(r["range"])) for r in reqs
                ]
                for dep_id, dep in self.deployments.items():
                    cur_v = dep["packages"].get(pkey)
                    if cur_v is not None and world_2.order(eco, cur_v) == v_ord:
                        self._via_cache.pop(dep_id, None)
            self.accepted_day = max(self.accepted_day, day)
            return 201, {
                "release": {
                    "ecosystem": eco,
                    "package": pkg,
                    "version": ver,
                    "day": day,
                    "requires": reqs,
                }
            }

        if path == "/yanks":
            eco = body.get("ecosystem", "plain")
            pkg = body["package"]
            ver = body["version"]
            pkey = (eco, pkg)
            v_ord = world_2.order(eco, ver)
            orig = next((vs for o, vs in self.all_releases.get(pkey, ()) if o == v_ord), None)
            if orig is None:
                return 409, {"error": "unknown_release"}
            yords = self.yanked_ords.setdefault(pkey, set())
            if v_ord in yords:
                return 409, {"error": "already_yanked"}
            yords.add(v_ord)
            self.yanked_strings.setdefault(pkey, []).append(orig)
            self._rebuild_active(pkey)
            self.accepted_day = max(self.accepted_day, day)
            return 200, {"yank": {"ecosystem": eco, "package": pkg, "version": orig, "day": day}}

        if path == "/freezes":
            dep_id = body["deployment_id"]
            dep = self.deployments[dep_id]
            dep["freezes"].append((body["from"], body["until"]))
            self.accepted_day = max(self.accepted_day, day)
            return 201, {
                "freeze": {
                    "deployment_id": dep_id,
                    "from": body["from"],
                    "until": body["until"],
                    "day": day,
                }
            }

        if path == "/advisories":
            adv_id = body["advisory_id"]
            eco = body.get("ecosystem", "plain")
            pkg = body["package"]
            pkey = (eco, pkg)
            rec = {
                "advisory_id": adv_id,
                "ecosystem": eco,
                "package": pkg,
                "ranges": [dict(r) for r in body["ranges"]],
                "severity": body["severity"],
                "likelihood": body["likelihood"],
                "published_day": day,
                "exploited_day": None,
            }
            self.advisories[adv_id] = rec
            self.adv_by_pkg.setdefault(pkey, []).append(adv_id)
            adv_ranges = rec["ranges"]
            adv_fb = world_2.fix_by(day, rec["severity"])
            for dep_id, dep in self.deployments.items():
                ver = dep["packages"].get(pkey)
                if ver is not None and world_2.inside(eco, ver, adv_ranges):
                    held_map = self.open_exposures[dep_id]
                    if adv_id in held_map:
                        held_map[adv_id]["version"] = ver
                    else:
                        held_map[adv_id] = {
                            "deployment_id": dep_id,
                            "advisory_id": adv_id,
                            "ecosystem": eco,
                            "package": pkg,
                            "version": ver,
                            "opened_day": day,
                            "fix_by": adv_fb,
                        }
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
            dep["packages"] = {
                (row.get("ecosystem", "plain"), row["package"]): row["version"]
                for row in body["packages"]
            }
            dep["last_scan_day"] = day
            self._via_cache.pop(dep_id, None)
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
            hist = {
                "past_plan_slots": list(self.past_plan_slots),
                "yanked_releases": {k: list(v) for k, v in self.yanked_strings.items()},
                "release_requires": self.release_requires,
            }
            # Pause cyclic GC strictly across the in-process planner call so simulator-side
            # world_3.World.ends snapshots (hundreds of thousands of live dicts) do not inject
            # cross-process GC pauses into planner CPU latency measurements.
            gc_was = gc.isenabled()
            gc.disable()
            t0 = time.perf_counter()
            try:
                upgrades = self.planner_fn(
                    day,
                    slots,
                    self.deployments,
                    self.active_releases,
                    self.advisories,
                    exp_rows,
                    hist,
                )
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if gc_was:
                    gc.enable()
            self.plan_times_ms.append(dt_ms)
            self.past_plan_slots.append((day, slots))
            self.accepted_day = max(self.accepted_day, day)
            self._save_snapshot(day, exp_rows if day == self.accepted_day else None)
            return 201, {"plan": {"day": day, "slots": slots, "upgrades": upgrades}}

        raise ValueError(f"Unhandled POST path: {path}")

    def get(self, path: str, token: str, **params: Any) -> dict[str, Any]:
        del token
        as_of = params.get("as_of")

        if path == "/exposures":
            if as_of is not None:
                rows = list(self.day_exposures[int(as_of)])
            else:
                rows = self._build_exposure_rows(self.accepted_day)
            eco = params.get("ecosystem")
            if eco:
                rows = [r for r in rows if r["ecosystem"] == eco]
            after = params.get("after")
            if after:
                a_dep, a_adv = after.split("/")
                rows = [r for r in rows if (r["deployment_id"], r["advisory_id"]) > (a_dep, a_adv)]
            limit = int(params.get("limit", 100))
            page = rows[:limit]
            return {"exposures": page, "has_more": len(rows) > limit}

        if path == "/summary":
            if as_of is not None:
                return dict(self.day_summary[int(as_of)])
            rows = self._build_exposure_rows(self.accepted_day)
            return self._compute_summary(self.accepted_day, rows)

        if path.startswith("/deployments/"):
            dep_id = path.split("/")[2]
            if as_of is not None:
                return {"deployment": self.day_deployments[int(as_of)][dep_id]}
            return {"deployment": self._dep_response(dep_id)}

        if path.startswith("/advisories/"):
            adv_id = path.split("/")[2]
            return {"advisory": dict(self.advisories[adv_id])}

        raise ValueError(f"Unhandled GET path: {path}")


# ---------------------------------------------------------------------------
# Shared Stage 3 Context & Rule-3-Safe Materializer for H1-H4
# ---------------------------------------------------------------------------


class _Stage3Ctx:
    """Shared fast context for Stage 3 candidate solvers (closures, horizon loss, preventive)."""

    def __init__(
        self,
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None,
        horizon: int = P.DEFAULT_HORIZON,
        alpha: float = P.DEFAULT_ALPHA,
    ) -> None:
        self.day = day
        self.slots = slots
        self.deployments = deployments
        self.advisories = advisories
        self.open_exposures = open_exposures
        self.history = history
        self.horizon = horizon
        self.dow = day % 7

        self.sorted_rels = P._sorted_releases(releases)
        self.req_index = P._build_req_index(history)
        self.fleet_inc = P._build_fleet_incoming_ranges(self.req_index)

        # Build global undirected requirement adjacency per ecosystem for fast component slicing
        self.eco_adj: dict[str, dict[str, set[str]]] = {}
        for (eco, holder, _vo), reqs in self.req_index.items():
            adj = self.eco_adj.setdefault(eco, {})
            hs = adj.setdefault(holder, set())
            for dp, _, _ in reqs:
                hs.add(dp)
                adj.setdefault(dp, set()).add(holder)

        tau = P._estimate_tau(advisories)
        self.inv_tau = 1.0 / tau
        self.decay = [0.0 if dt == 0 else (1.0 - math.exp(-dt * self.inv_tau)) for dt in range(horizon)]
        self.caps = P._estimate_future_slots(day, slots, history, horizon, alpha)

        self.raw_pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        for aid, adv in advisories.items():
            self.raw_pkg_advs.setdefault((adv["ecosystem"], adv["package"]), []).append((aid, adv))
        self._parsed_pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any], list[Any]]]] = {}
        self._hits_cache: dict[tuple[tuple[str, str], tuple[Any, ...]], tuple[str, ...]] = {}
        self._adv_prefix_cache: dict[str, tuple[list[int], int]] = {}

        self.eligible_today: dict[str, dict[str, Any]] = {}
        for dep_id in sorted(deployments):
            dep = deployments[dep_id]
            if self.dow in dep["windows"] and not P.is_frozen(dep, day):
                self.eligible_today[dep_id] = dep

        self._dep_maps_cache: dict[str, Any] = {}
        self._dep_eco_cache: dict[tuple[str, str], Any] = {}
        self._eval_cache: dict[tuple[str, frozenset[str], frozenset[str]], tuple[int, list[tuple[int, int]], dict[int, int], int] | None] = {}
        self._win_cache: dict[tuple[int, ...], tuple[list[int], int, float, float]] = {}
        self._dep_feas_cache: dict[str, tuple[list[int], int, float, float]] = {}

        # Group open exposures by (dep_id, eco, pkg)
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
        res = [(aid, adv, P._parse_ranges(eco, adv["ranges"])) for aid, adv in raw]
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
        out = [aid for aid, _a, pr in padvs if P.version_in_parsed_ranges(vo, pr)]
        res = tuple(out)
        self._hits_cache[ck] = res
        return res

    def get_dep_eco(self, dep_id: str, eco: str) -> Any:
        er, rv = self.get_dep_maps(dep_id)
        return er.get(eco, {}), rv.get(eco, {})

    def get_dep_maps(self, dep_id: str) -> Any:
        cached = self._dep_maps_cache.get(dep_id)
        if cached is None:
            cached = P._dep_eco_maps(self.deployments[dep_id], self.req_index)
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
            val = sev * 10 * P.COST_SCALE
            res = ([val * t for t in range(h + 1)], val)
        else:
            p = adv.get("likelihood", 0) / 1000.0
            if p <= 0.0:
                val = sev * P.COST_SCALE
                res = ([val * t for t in range(h + 1)], val)
            else:
                age = max(0, self.day - adv["published_day"])
                s_a = math.exp(-age * self.inv_tau)
                p_cond = (p * s_a) / ((1.0 - p) + p * s_a)
                nine_p = 9.0 * p_cond
                base = sev * P.COST_SCALE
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
        """Evaluate net horizon loss curve (overflow, opts_list, cmap, today_w_net) for a multi-pkg closure."""
        feas, next_dt, avg_gap, _ew = self.get_dep_feas(dep_id)
        if not feas:
            return None
        dep_eco_exps = self.open_by_dep_eco.get((dep_id, eco), {})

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
            return None

        eck = (dep_id, frozenset(aid for aid, _ in closed_list), frozenset(opened_list))
        if eck in self._eval_cache:
            return self._eval_cache[eck]

        dep = self.deployments[dep_id]
        crit = dep["criticality"]
        delta_terms: list[tuple[tuple[list[int], int], int, int]] = []
        today_net = 0

        for aid, fb in closed_list:
            delta_terms.append((self.get_adv_prefix(aid), fb - self.day + 1, 1))
            adv = self.advisories[aid]
            today_net += P.exposure_weight(crit, adv["severity"], adv.get("exploited_day"), self.day, fb)

        for aid in opened_list:
            adv = self.advisories[aid]
            fb_new = P.fix_by_for(self.day, adv["severity"])
            delta_terms.append((self.get_adv_prefix(aid), fb_new - self.day + 1, -1))
            today_net -= P.exposure_weight(crit, adv["severity"], adv.get("exploited_day"), self.day, fb_new)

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
        return res

    def extract_closures(
        self,
        today_only: bool = False,
        all_pareto: bool = True,
        max_depth: int = 5,
    ) -> dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]]:
        """Component-cached fleet-aligned closure extraction for every exposed (dep_id, eco, pkg)."""
        comp_cache: dict[Any, list[tuple[tuple[str, tuple[Any, ...], str], ...]]] = {}
        result: dict[tuple[str, str, str], list[tuple[tuple[str, tuple[Any, ...], str], ...]]] = {}

        for (dep_id, eco, root_pkg) in sorted(self.open_by_triple):
            if today_only and dep_id not in self.eligible_today:
                continue
            feas, _, _, _ = self.get_dep_feas(dep_id)
            if not feas:
                continue
            key = (eco, root_pkg)
            rels = self.sorted_rels.get(key)
            if not rels:
                continue

            eco_run, eco_rv = self.get_dep_eco(dep_id, eco)
            if root_pkg not in eco_run:
                continue
            run_ord = eco_run[root_pkg]

            # Build connected component of root_pkg inside eco_run
            adj = self.eco_adj.get(eco)
            if not adj or root_pkg not in adj:
                comp_pkgs = (root_pkg,)
            else:
                seen_c = {root_pkg}
                stack = [root_pkg]
                while stack:
                    u = stack.pop()
                    for nb in adj.get(u, ()):
                        if nb in eco_run and nb not in seen_c:
                            seen_c.add(nb)
                            stack.append(nb)
                comp_pkgs = tuple(sorted(seen_c))

            exps = self.open_by_triple[(dep_id, eco, root_pkg)]
            open_aids = frozenset(e["advisory_id"] for e in exps)
            use_pareto = all_pareto and eco != "plain"
            comp_key = (
                eco,
                root_pkg,
                open_aids,
                tuple((p, eco_run[p]) for p in comp_pkgs),
                use_pareto,
            )
            cached = comp_cache.get(comp_key)
            if cached is not None:
                if cached:
                    result[(dep_id, eco, root_pkg)] = cached
                continue

            # Candidate closing versions of root_pkg grouped by equivalence classes
            if eco == "plain":
                # Plain packages NEVER share slots across fleet; only local incoming ranges matter!
                local_inc_root = [(r_in, r_fx) for _h, r_in, r_fx in eco_rv.get(root_pkg, ())]
                inc_ranges = local_inc_root
            else:
                inc_ranges = self.fleet_inc.get(key)

            class_rep: dict[Any, tuple[int, tuple[Any, ...], str, int]] = {}
            for idx, (vo, vs) in enumerate(rels):
                if vo <= run_ord:
                    continue
                hits = self.get_hits(key, vo)
                if not any(aid not in hits for aid in open_aids):
                    continue
                mask = 0
                if inc_ranges:
                    for bi, (r_in, r_fx) in enumerate(inc_ranges):
                        if (r_in is None or vo >= r_in) and (r_fx is None or vo < r_fx):
                            mask |= 1 << bi
                sig = (hits, self.req_index.get((eco, root_pkg, vo), ()), mask)
                class_rep[sig] = (len(hits), vo, vs, idx)

            if not class_rep:
                comp_cache[comp_key] = []
                continue

            cand_targets = sorted(class_rep.values(), key=lambda x: (x[0], -x[3]))
            cand_targets = cand_targets[: (4 if use_pareto else 4)]

            # Slice running & rev_reqs to ONLY the connected component + share caches across targets!
            if len(comp_pkgs) < len(eco_run):
                comp_run = {p: eco_run[p] for p in comp_pkgs}
                comp_rv = {p: eco_rv[p] for p in comp_pkgs if p in eco_rv}
            else:
                comp_run = eco_run
                comp_rv = eco_rv

            shared_sat: dict[Any, bool] = {}
            shared_helper: dict[str, list[tuple[tuple[Any, ...], str]]] = {}
            found_closures: list[tuple[tuple[str, tuple[Any, ...], str], ...]] = []
            seen_cset: set[frozenset[tuple[str, tuple[Any, ...]]]] = set()

            for nhits, vo, vs, _idx in cand_targets:
                # O(1) zero-req fast path!
                if root_pkg not in comp_rv and not self.req_index.get((eco, root_pkg, vo)):
                    c_tuple: tuple[tuple[str, tuple[Any, ...], str], ...] = ((root_pkg, vo, vs),)
                    ckey = frozenset(((root_pkg, vo),))
                    if ckey not in seen_cset:
                        seen_cset.add(ckey)
                        found_closures.append(c_tuple)
                        if not use_pareto and nhits == 0:
                            break
                    continue

                cl = P._find_pareto_closures_for_target(
                    eco=eco,
                    root_pkg=root_pkg,
                    root_vo=vo,
                    root_vs=vs,
                    running=comp_run,
                    rev_reqs=comp_rv,
                    sorted_rels=self.sorted_rels,
                    req_index=self.req_index,
                    pkg_hits_fn=self.get_hits,
                    max_depth=max_depth,
                    shared_req_sat=shared_sat,
                    shared_helper_newer=shared_helper,
                )
                if cl is not None:
                    c_tuple = tuple(sorted((p, pvo, pvs) for p, (pvo, pvs) in cl.items()))
                    ckey = frozenset((p, pvo) for p, pvo, _ in c_tuple)
                    if ckey not in seen_cset:
                        seen_cset.add(ckey)
                        found_closures.append(c_tuple)
                        if not use_pareto and len(c_tuple) == 1 and nhits == 0:
                            break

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
        """Materialize Day-0 actions safely with Rule-3 verification, 0-slot piggybacking,
        exact multi-hop Rule 4 fill, and Rule-3-safe spare-slot preventive fill."""
        upgrades: list[dict[str, str]] = []
        chosen_triples: set[tuple[str, str, str]] = set()
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]] = {}
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
        used_slots = 0

        def can_commit_closure(
            dep_id: str,
            eco: str,
            closure: tuple[tuple[str, tuple[Any, ...], str], ...],
        ) -> tuple[bool, int, list[tuple[str, tuple[Any, ...], str]]]:
            if dep_id not in self.eligible_today:
                return False, 0, []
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
                    return False, 0, []
                if p in existing:
                    if existing[p] != vo:
                        return False, 0, []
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
            if not to_add:
                return False, 0, []
            if used_slots + need > self.slots:
                return False, 0, []
            if P._first_broken_req(eco, eco_run, rv.get(eco, {}), trial, self.req_index) is not None:
                return False, 0, []
            return True, need, to_add

        def commit_closure(
            dep_id: str,
            eco: str,
            closure: tuple[tuple[str, tuple[Any, ...], str], ...],
        ) -> bool:
            nonlocal used_slots
            ok, need, to_add = can_commit_closure(dep_id, eco, closure)
            if not ok:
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

        # 1. Activate every today-eligible non-plain closure whose actions are a subset of selected_nonplain_actions
        sel_act_ords = {(eco, p, vo) for eco, p, vo, _vs in selected_nonplain_actions}
        np_candidates: list[tuple[int, str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
        for (dep_id, eco, _pkg), clist in all_closures.items():
            if eco == "plain" or dep_id not in self.eligible_today:
                continue
            for cl in clist:
                if all((eco, p, vo) in sel_act_ords for p, vo, _ in cl):
                    ev = self.eval_closure(dep_id, eco, cl)
                    if ev is not None:
                        np_candidates.append((-ev[0], dep_id, eco, cl))
        np_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        for _neg_val, dep_id, eco, cl in np_candidates:
            commit_closure(dep_id, eco, cl)

        # 2. Commit selected plain closures
        for dep_id, cl in selected_plain_closures:
            commit_closure(dep_id, "plain", cl)

        # 3. 0-slot reactive piggybacking for any remaining non-plain closure whose actions are ALL in opened_bundles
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
        used_slots = P._exact_rule4_fill(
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

        # 5. Rule-3-safe 0-slot preventive piggybacking & spare-slot preventive fill
        if use_preventive and self.eligible_today:
            self._apply_safe_preventive(
                upgrades=upgrades,
                chosen_triples=chosen_triples,
                dep_moved=dep_moved,
                opened_bundles=opened_bundles,
                used_slots=used_slots,
                commit_closure=commit_closure,
            )

        return upgrades

    def _apply_safe_preventive(
        self,
        upgrades: list[dict[str, str]],
        chosen_triples: set[tuple[str, str, str]],
        dep_moved: dict[tuple[str, str], dict[str, tuple[Any, ...]]],
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]],
        used_slots: int,
        commit_closure: Any,
    ) -> None:
        """Rule-3-safe preventive 0-slot piggybacking and spare-slot fill."""
        del upgrades
        in_win_pkgs: set[tuple[str, str]] = set()
        for dep in self.eligible_today.values():
            in_win_pkgs.update(dep["packages"].keys())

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
        for key in sorted(in_win_pkgs):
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
                    yo = P.order(eco, yv)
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

        for dep_id, dep in self.eligible_today.items():
            crit = dep["criticality"]
            _feas, gap, _avg_gap, ewait = self.get_dep_feas(dep_id)
            imm_c1 = 0.5 * gap * (gap - 1)
            ongoing_c1 = 10.0 * ewait
            c2_pen = 10.0 * (2.0 + ewait)
            base_factor = crit * avg_sev * 1.45

            er, rv = self.get_dep_maps(dep_id)
            for key in sorted(dep["packages"]):
                eco, pkg = key
                if (dep_id, eco, pkg) in self.open_by_triple or (dep_id, eco, pkg) in chosen_triples:
                    continue
                sinfo = pkg_safe_latest.get(key)
                if sinfo is None:
                    continue
                safe_idx, safe_ord, safe_str, L, all_ords = sinfo
                run_ord = er[eco][pkg]
                if safe_ord <= run_ord:
                    continue
                # Quick Rule-3 check for single-package preventive move
                trial = dict(dep_moved.get((dep_id, eco), {}))
                trial[pkg] = safe_ord
                if P._first_broken_req(eco, er[eco], rv.get(eco, {}), trial, self.req_index) is not None:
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
                if eco == "plain":
                    prev_plains.append((val, dep_id, eco, pkg, safe_str, safe_ord))
                else:
                    prev_bundles.setdefault((eco, pkg, safe_str, safe_ord), []).append((dep_id, val))

        # 0-slot preventive piggybacking on already-opened bundles
        for (eco, pkg, target_str, target_ord), pmembers in prev_bundles.items():
            if (eco, pkg, target_ord) in opened_bundles:
                for dep_id, _val in pmembers:
                    commit_closure(dep_id, eco, ((pkg, target_ord, target_str),))

        # Spare-slot preventive fill (ONLY if spare slots remain!)
        if len(opened_bundles) + sum(1 for _, e, _ in chosen_triples if e == "plain") < self.slots:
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
# Candidate H1: Myopic Bundle Greedy
# ---------------------------------------------------------------------------


def h1_myopic_greedy(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """H1: Myopic Bundle Greedy by today_weight / marginal_slots + fleet sharing + Rule 4."""
    if slots <= 0:
        return []
    ctx = _Stage3Ctx(day, slots, deployments, releases, advisories, open_exposures, history)
    closures = ctx.extract_closures(today_only=True, all_pareto=False)

    # Group non-plain by action-set A; keep plain per deployment
    np_groups: dict[frozenset[tuple[str, str, tuple[Any, ...], str]], dict[tuple[str, str], int]] = {}
    plain_items: list[tuple[int, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []

    for (dep_id, eco, pkg), clist in closures.items():
        cl = clist[0]
        ev = ctx.eval_closure(dep_id, eco, cl)
        if ev is None or ev[3] <= 0:
            continue
        tw = ev[3]
        if eco == "plain":
            plain_items.append((tw, dep_id, cl))
        else:
            aset = frozenset((eco, p, vo, vs) for p, vo, vs in cl)
            gm = np_groups.setdefault(aset, {})
            if tw > gm.get((dep_id, pkg), 0):
                gm[(dep_id, pkg)] = tw

    selected_acts: set[tuple[str, str, tuple[Any, ...], str]] = set()
    selected_plains: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    covered_dp: set[tuple[str, str]] = set()
    used = 0
    used_plain_idx: set[int] = set()

    while used < slots:
        rem = slots - used
        best_ratio = 0.0
        best_choice: tuple[str, Any] | None = None

        for aset, gm in np_groups.items():
            new_acts = [a for a in aset if a not in selected_acts]
            m = len(new_acts)
            if m == 0 or m > rem:
                continue
            gain = sum(w for dp, w in gm.items() if dp not in covered_dp)
            if gain <= 0:
                continue
            ratio = gain / m
            if ratio > best_ratio:
                best_ratio = ratio
                best_choice = ("np", (aset, gm, m))

        for idx, (tw, dep_id, cl) in enumerate(plain_items):
            if idx in used_plain_idx:
                continue
            m = len(cl)
            if m > rem:
                continue
            if any((dep_id, p) in covered_dp for p, _, _ in cl):
                continue
            ratio = tw / m
            if ratio > best_ratio:
                best_ratio = ratio
                best_choice = ("plain", (idx, dep_id, cl, m))

        if best_choice is None:
            break
        kind, payload = best_choice
        if kind == "np":
            aset, gm, m = payload
            selected_acts.update(aset)
            covered_dp.update(gm.keys())
            used += m
        else:
            idx, dep_id, cl, m = payload
            used_plain_idx.add(idx)
            selected_plains.append((dep_id, cl))
            for p, _, _ in cl:
                covered_dp.add((dep_id, p))
            used += m

    return ctx.materialize_and_finish(selected_acts, selected_plains, closures, use_preventive=False)


# ---------------------------------------------------------------------------
# Candidate H2: Rolling-Horizon Opportunity-Cost + Submodular Shared-Bundle Solver
# ---------------------------------------------------------------------------


def h2_horizon_submodular(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """H2: Stage-2 style Rolling-Horizon SSP + Submodular Multi-Day Shared-Bundle Facility Location."""
    if slots <= 0:
        return []
    ctx = _Stage3Ctx(day, slots, deployments, releases, advisories, open_exposures, history)
    closures = ctx.extract_closures(today_only=False, all_pareto=False)
    h = ctx.horizon

    ssp_meta: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
    # Multi-slot plain or non-plain action-set bundles
    # Each bundle: (is_plain, cost_set_or_size, members=[(dep_id, ov, cmap)])
    np_bundles_map: dict[frozenset[tuple[str, str, tuple[Any, ...], str]], list[tuple[str, int, dict[int, int]]]] = {}
    multi_plain: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...], int, dict[int, int]]] = []

    seen_dep_cl: set[tuple[str, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = set()
    for (dep_id, eco, _pkg), clist in closures.items():
        cl = clist[0]
        dck = (dep_id, eco, cl)
        if dck in seen_dep_cl:
            continue
        seen_dep_cl.add(dck)
        ev = ctx.eval_closure(dep_id, eco, cl)
        if ev is None:
            continue
        ov, opts_list, cmap, _tw = ev
        if eco == "plain":
            if len(cl) == 1:
                ssp_meta.append((dep_id, cl))
                ssp_opts.append((ov, opts_list))
            else:
                multi_plain.append((dep_id, cl, ov, cmap))
        else:
            aset = frozenset((eco, p, vo, vs) for p, vo, vs in cl)
            np_bundles_map.setdefault(aset, []).append((dep_id, ov, cmap))

    ssp = P._IncrementalSSP(ssp_opts, ctx.caps, h)
    slot_price = ssp.exact_slot_prices()

    # Build unified multi-day bundle list: non-plain action sets + multi-slot plain closures
    b_asets: list[frozenset[tuple[str, str, tuple[Any, ...], str]] | None] = []
    b_plains: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]] | None] = []
    b_mems: list[list[tuple[str, int, dict[int, int]]]] = []
    b_sizes: list[int] = []

    for aset in sorted(np_bundles_map, key=lambda s: sorted((e, p, vo) for e, p, vo, _ in s)):
        b_asets.append(aset)
        b_plains.append(None)
        b_mems.append(np_bundles_map[aset])
        b_sizes.append(len(aset))
    for dep_id, cl, ov, cmap in multi_plain:
        b_asets.append(None)
        b_plains.append((dep_id, cl))
        b_mems.append([(dep_id, ov, cmap)])
        b_sizes.append(len(cl))

    n_b = len(b_mems)
    b_open: list[set[int]] = [set() for _ in range(n_b)]
    b_cur: list[list[int]] = [[ov for _, ov, _ in mems] for mems in b_mems]
    b_by_t: list[list[list[tuple[int, int]]]] = []
    for mems in b_mems:
        bt: list[list[tuple[int, int]]] = [[] for _ in range(h)]
        for mi, (_d, _ov, cmap) in enumerate(mems):
            for t, ct in cmap.items():
                bt[t].append((mi, ct))
        b_by_t.append(bt)

    day_opened_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(h)]

    def marginal_slots(bi: int, t: int) -> int:
        aset = b_asets[bi]
        if aset is None:
            return b_sizes[bi]
        opened_t = day_opened_acts[t]
        return sum(1 for a in aset if a not in opened_t)

    b_heap: list[tuple[float, int, int]] = []
    for bi in range(n_b):
        bt = b_by_t[bi]
        cur = b_cur[bi]
        for t in range(h):
            m = marginal_slots(bi, t)
            if m <= 0 or ssp.cap[t] < m or not bt[t]:
                continue
            mg = sum(cur[mi] - ct for mi, ct in bt[t] if ct < cur[mi])
            net = mg - m * slot_price[t]
            if net > 0:
                b_heap.append((-net / m, bi, t))
    heapq.heapify(b_heap)

    while b_heap:
        neg_rate, bi, t = heapq.heappop(b_heap)
        if t in b_open[bi]:
            continue
        m = marginal_slots(bi, t)
        if m == 0:
            # Already fully covered on day t for 0 slots!
            b_open[bi].add(t)
            cur = b_cur[bi]
            for mi, ct in b_by_t[bi][t]:
                if ct < cur[mi]:
                    cur[mi] = ct
            continue
        if ssp.cap[t] < m:
            continue
        cur = b_cur[bi]
        mg = sum(cur[mi] - ct for mi, ct in b_by_t[bi][t] if ct < cur[mi])
        net = mg - m * slot_price[t]
        if net <= 0:
            continue
        rate = net / m
        if rate < -neg_rate - 1e-6:
            heapq.heappush(b_heap, (-rate, bi, t))
            continue

        b_open[bi].add(t)
        if b_asets[bi] is not None:
            day_opened_acts[t].update(b_asets[bi])  # type: ignore[arg-type]
        for mi, ct in b_by_t[bi][t]:
            if ct < cur[mi]:
                cur[mi] = ct
        need_reprice = False
        for _ in range(m):
            old_cnt = ssp.count[t]
            ssp.shrink_cap(t)
            if old_cnt >= ssp.cap[t]:
                need_reprice = True
        if need_reprice:
            slot_price = ssp.exact_slot_prices()

    sel_acts = set(day_opened_acts[0])
    sel_plains: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    for bi in range(n_b):
        if 0 in b_open[bi] and b_plains[bi] is not None:
            sel_plains.append(b_plains[bi])  # type: ignore[arg-type]
    for j, a in enumerate(ssp.assign):
        if a == 0:
            sel_plains.append(ssp_meta[j])

    return ctx.materialize_and_finish(sel_acts, sel_plains, closures, use_preventive=True)


# ---------------------------------------------------------------------------
# Candidate H3: Version-Aligned Pareto Closure + Hypergraph Budget-Split Knapsack
# ---------------------------------------------------------------------------


def _plain_ssp_curve(
    ssp_opts: list[tuple[int, list[tuple[int, int]]]],
    caps: list[int],
    horizon: int,
    max_s: int,
) -> tuple[list[int], list[list[int]], list[int]]:
    """Compute exact V_plain_ssp[s] and Day-0 plain job indices for EVERY Day-0 budget s=0..max_s.

    Returns (V_curve[0..max_s], day0_jobs_at[0..max_s], future_prices_at_full[0..H-1]).
    """
    c = list(caps)
    c[0] = max_s
    ssp = P._IncrementalSSP(ssp_opts, c, horizon)
    fut_prices = ssp.exact_slot_prices()

    # Record day-0 jobs and shrink cap[0] from max_s down to 0
    jobs_at: list[list[int]] = [[] for _ in range(max_s + 1)]
    marginals: list[int] = [0] * (max_s + 1)  # marginal value of the s-th slot on Day 0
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


def h3_pareto_knapsack(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """H3: Version-Aligned Pareto Closures + Exact Day-0 Budget-Split Knapsack."""
    if slots <= 0:
        return []
    ctx = _Stage3Ctx(day, slots, deployments, releases, advisories, open_exposures, history)
    closures = ctx.extract_closures(today_only=False, all_pareto=True)
    h = ctx.horizon

    ssp_meta: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
    multi_plain_d0: list[tuple[int, int, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []

    # Collect Day-0 non-plain action-sets with ALL Pareto alternatives
    np_by_aset: dict[
        frozenset[tuple[str, str, tuple[Any, ...], str]],
        dict[tuple[str, str], tuple[int, dict[int, int]]],
    ] = {}

    seen_plain_cl: set[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = set()
    for (dep_id, eco, pkg), clist in closures.items():
        if eco == "plain":
            # Pick best size-1 closure if available, else smallest closure
            best_cl = min(clist, key=lambda ct: len(ct))
            pck = (dep_id, best_cl)
            if pck in seen_plain_cl:
                continue
            seen_plain_cl.add(pck)
            ev = ctx.eval_closure(dep_id, eco, best_cl)
            if ev is None:
                continue
            ov, opts_list, cmap, _tw = ev
            if len(best_cl) == 1:
                ssp_meta.append((dep_id, best_cl))
                ssp_opts.append((ov, opts_list))
            elif 0 in cmap and len(best_cl) <= slots:
                multi_plain_d0.append((ov, cmap, dep_id, best_cl))  # type: ignore[arg-type]
        else:
            for cl in clist:
                if len(cl) > slots:
                    continue
                ev = ctx.eval_closure(dep_id, eco, cl)
                if ev is None:
                    continue
                ov, _ol, cmap, _tw = ev
                if 0 not in cmap:
                    continue
                aset = frozenset((eco, p, vo, vs) for p, vo, vs in cl)
                gm = np_by_aset.setdefault(aset, {})
                prev = gm.get((dep_id, pkg))
                if prev is None or ov > prev[0]:
                    gm[(dep_id, pkg)] = (ov, cmap)

    v_plain_ssp, plain_jobs_at, fut_prices = _plain_ssp_curve(ssp_opts, ctx.caps, h, slots)

    # Value multi-slot plain closures on Day 0 against best future day + future slot prices
    plain_multi_items: list[tuple[int, int, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    for ov, cmap, dep_id, cl in multi_plain_d0:  # type: ignore[misc]
        w = len(cl)
        best_fut = ov
        for t, ct in cmap.items():
            if t > 0:
                cand_fut = ct + w * fut_prices[t]
                if cand_fut < best_fut:
                    best_fut = cand_fut
        val0 = best_fut - cmap[0]
        if val0 > 0:
            plain_multi_items.append((w, val0, dep_id, cl))

    # Convolve V_plain_ssp with multi-slot plain closures (0/1 Knapsack over 0..slots)
    dp_plain_val = list(v_plain_ssp)
    dp_plain_pick: list[tuple[int, list[int]]] = [(s, []) for s in range(slots + 1)]
    for idx, (w, val0, _dep_id, _cl) in enumerate(plain_multi_items):
        for s in range(slots, w - 1, -1):
            nv = dp_plain_val[s - w] + val0
            if nv > dp_plain_val[s]:
                dp_plain_val[s] = nv
                base_s, base_list = dp_plain_pick[s - w]
                dp_plain_pick[s] = (base_s, base_list + [idx])

    # Value each Day-0 non-plain action-set against best future opening day (with cohort sharing!)
    # First check full-cohort future windows per action-set (including non-today peers!)
    np_items: list[tuple[int, int, frozenset[tuple[str, str, tuple[Any, ...], str]], set[tuple[str, str]]]] = []
    for aset, gm in np_by_aset.items():
        w = len(aset)
        # Compute best future opening cost for this Day-0 cohort
        # Option A: never open (overflow)
        best_fut_total = sum(ov for ov, _ in gm.values())
        # Option B: open on single best future day t >= 1
        for t in range(1, h):
            if ctx.caps[t] < w:
                continue
            cost_t = w * fut_prices[t]
            for ov, cmap in gm.values():
                cost_t += cmap.get(t, ov)
            if cost_t < best_fut_total:
                best_fut_total = cost_t
        d0_cost = sum(cmap[0] for _ov, cmap in gm.values())
        val0 = best_fut_total - d0_cost
        if val0 > 0:
            np_items.append((w, val0, aset, set(gm.keys())))

    # Deduplicate overlapping action-sets by grouping into connected components by shared (dep, pkg) OR action
    # and running exact 0/1 Knapsack over disjoint components (picking best action-set or union per component)
    dp_np_val = [0] * (slots + 1)
    dp_np_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(slots + 1)]

    # Build connected components of np_items sharing actions or (dep, pkg)
    n_np = len(np_items)
    parent = list(range(n_np))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    act_owner: dict[Any, int] = {}
    dp_owner: dict[Any, int] = {}
    for i, (_w, _v, aset, dps) in enumerate(np_items):
        for a in aset:
            if a in act_owner:
                union(i, act_owner[a])
            else:
                act_owner[a] = i
        for dp_k in dps:
            if dp_k in dp_owner:
                union(i, dp_owner[dp_k])
            else:
                dp_owner[dp_k] = i

    comps: dict[int, list[int]] = {}
    for i in range(n_np):
        comps.setdefault(find(i), []).append(i)

    for idxs in comps.values():
        # Build component option curve comp_best[c] = (val, act_set)
        comp_best: dict[int, tuple[int, set[tuple[str, str, tuple[Any, ...], str]]]] = {}
        # Sort top items in component
        idxs.sort(key=lambda i: (-np_items[i][1] / np_items[i][0], -np_items[i][1]))
        sub = idxs[:10]
        # Exact subset enumeration for small components (handles hub overlaps & multi-version choice!)
        m_sub = len(sub)
        if m_sub <= 8:
            for mask in range(1, 1 << m_sub):
                u_acts: set[tuple[str, str, tuple[Any, ...], str]] = set()
                u_dps: dict[tuple[str, str], int] = {}
                for b in range(m_sub):
                    if mask & (1 << b):
                        ii = sub[b]
                        u_acts.update(np_items[ii][2])
                        if len(u_acts) > slots:
                            break
                        gm = np_by_aset[np_items[ii][2]]
                        for dpk, (ov, cmap) in gm.items():
                            # Individual value estimate
                            gain_d = ov - cmap[0]
                            for t in range(1, h):
                                if t in cmap and ctx.caps[t] >= len(np_items[ii][2]):
                                    g2 = cmap[t] + (len(np_items[ii][2]) * fut_prices[t]) // max(1, len(gm)) - cmap[0]
                                    if g2 < gain_d:
                                        gain_d = g2
                            if gain_d > u_dps.get(dpk, 0):
                                u_dps[dpk] = gain_d
                else:
                    c_cost = len(u_acts)
                    c_val = sum(u_dps.values())
                    if c_cost <= slots and c_val > 0:
                        prev = comp_best.get(c_cost)
                        if prev is None or c_val > prev[0]:
                            comp_best[c_cost] = (c_val, u_acts)
        else:
            # Greedy incremental curve for larger components
            cur_acts: set[tuple[str, str, tuple[Any, ...], str]] = set()
            cur_dps: dict[tuple[str, str], int] = {}
            for _ in range(min(len(idxs), slots)):
                best_i = -1
                best_r = 0.0
                best_add: dict[tuple[str, str], int] = {}
                for ii in idxs:
                    add_m = sum(1 for a in np_items[ii][2] if a not in cur_acts)
                    if len(cur_acts) + add_m > slots:
                        continue
                    gm = np_by_aset[np_items[ii][2]]
                    inc = 0
                    tmp_add: dict[tuple[str, str], int] = {}
                    for dpk, (ov, cmap) in gm.items():
                        gain_d = ov - cmap[0]
                        for t in range(1, h):
                            if t in cmap and ctx.caps[t] >= len(np_items[ii][2]):
                                g2 = cmap[t] + (len(np_items[ii][2]) * fut_prices[t]) // max(1, len(gm)) - cmap[0]
                                if g2 < gain_d:
                                    gain_d = g2
                        if gain_d > cur_dps.get(dpk, 0):
                            inc += gain_d - cur_dps.get(dpk, 0)
                            tmp_add[dpk] = gain_d
                    if inc <= 0:
                        continue
                    r = inc / max(0.5, float(add_m))
                    if r > best_r:
                        best_r = r
                        best_i = ii
                        best_add = tmp_add
                if best_i == -1:
                    break
                cur_acts.update(np_items[best_i][2])
                cur_dps.update(best_add)
                c_cost = len(cur_acts)
                c_val = sum(cur_dps.values())
                prev = comp_best.get(c_cost)
                if prev is None or c_val > prev[0]:
                    comp_best[c_cost] = (c_val, set(cur_acts))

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

    # Exact budget split: k* = argmax_k [V_shared(k) + V_plain(slots - k)]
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
        sel_plains.append((plain_multi_items[idx][2], plain_multi_items[idx][3]))

    return ctx.materialize_and_finish(sel_acts, sel_plains, closures, use_preventive=True)


# ---------------------------------------------------------------------------
# Candidate H4: Action-Hypergraph + Cohort-Amortized Exact Budget-Split Solver
# ---------------------------------------------------------------------------


def h4_hypergraph_budget_split(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
    use_deferral_cap: bool = True,
    symmetric_deferral: bool = False,
    use_preventive: bool = True,
) -> list[dict[str, str]]:
    """H4: Action-Hypergraph Multi-Day Cohort-Amortized Facility Location + Exact Budget-Split DP."""
    if slots <= 0:
        return []
    ctx = _Stage3Ctx(day, slots, deployments, releases, advisories, open_exposures, history)
    closures = ctx.extract_closures(today_only=False, all_pareto=True)
    h = ctx.horizon

    # 1. Partition exposures into:
    #    - size-1 plain jobs -> Incremental SSP
    #    - multi-slot plain closures -> compete across days 0..H-1 & Day-0 DP
    #    - non-plain exposure groups (dep_id, eco, root_pkg) with MULTIPLE Pareto closures!
    ssp_meta: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
    multi_plain_list: list[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...], int, dict[int, int]]] = []

    # Exposure group IDs for non-plain deployments so alternative closures for the SAME (dep, eco, pkg)
    # share ONE current-cost entry (zero double-counting across Pareto versions!)
    # group_ov[g] = max overflow, group_cur[g] = current best cost across opened days
    # group_options[g] = list of (aset_id, ov, cmap)
    aset_to_id: dict[frozenset[tuple[str, str, tuple[Any, ...], str]], int] = {}
    id_to_aset: list[frozenset[tuple[str, str, tuple[Any, ...], str]]] = []
    aset_groups: list[list[tuple[int, int, dict[int, int]]]] = []  # aid -> [(gid, ov, cmap)]
    group_ov: list[int] = []
    group_key: list[tuple[str, str, str]] = []

    seen_plain: set[tuple[str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = set()
    for (dep_id, eco, pkg), clist in closures.items():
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
            group_key.append((dep_id, eco, pkg))
            for aset, ov, cmap in evals:
                aid = aset_to_id.get(aset)
                if aid is None:
                    aid = len(id_to_aset)
                    aset_to_id[aset] = aid
                    id_to_aset.append(aset)
                    aset_groups.append([])
                # Normalize cost relative to max_ov so lower-gain versions carry their residual penalty
                adj_pen = max_ov - ov
                if adj_pen:
                    adj_cmap = {t: ct + adj_pen for t, ct in cmap.items()}
                else:
                    adj_cmap = cmap
                aset_groups[aid].append((gid, max_ov, adj_cmap))

    n_a = len(id_to_aset)
    n_g = len(group_ov)

    # Index: for each action-set aid and day t, which (gid, ct) are feasible on day t
    aset_by_t: list[list[list[tuple[int, int]]]] = []
    for aid in range(n_a):
        bt: list[list[tuple[int, int]]] = [[] for _ in range(h)]
        for gid, _ov, cmap in aset_groups[aid]:
            for t, ct in cmap.items():
                bt[t].append((gid, ct))
        aset_by_t.append(bt)

    # Also build reverse index: action -> list of aset_ids containing it (for cascade activation!)
    act_to_asets: dict[tuple[str, str, tuple[Any, ...], str], list[int]] = {}
    for aid, aset in enumerate(id_to_aset):
        for act in aset:
            act_to_asets.setdefault(act, []).append(aid)

    # 2. Multi-Day Shared-Action Hypergraph Facility Location (t = 0..H-1)
    #    jointly with Incremental-SSP (plain jobs) and multi-slot plain closures!
    ssp = P._IncrementalSSP(ssp_opts, ctx.caps, h)
    slot_price = ssp.exact_slot_prices()

    group_cur = list(group_ov)
    day_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(h)]
    day_active_asets: list[set[int]] = [set() for _ in range(h)]

    # Multi-slot plain state
    mp_cur = [ov for _, _, ov, _ in multi_plain_list]
    mp_open: list[set[int]] = [set() for _ in range(len(multi_plain_list))]

    def eval_aset_add(aid: int, t: int) -> tuple[int, int, list[int]]:
        """Return (marginal_slots, marginal_gain_with_cascades, newly_activated_aids)."""
        aset = id_to_aset[aid]
        s_t = day_acts[t]
        new_acts = aset - s_t
        m = len(new_acts)
        if m == 0:
            return 0, 0, []
        union_s = s_t | new_acts
        # Find ALL asets newly activated by union_s (cascade hub activations!)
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

    # Lazy greedy heap over ALL (day_t, kind, idx) across t=0..H-1
    heap: list[tuple[float, int, int, int]] = []  # (-net_per_slot, kind(0=np,1=mp), id, t)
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

            # Commit opening action-set `idx` on day `t` (plus cascades!)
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

    # 3. Exact Day-0 Budget-Split DP: k* = argmax_k [V_shared(k) + V_plain(slots - k)]
    # Freeze future schedule t = 1..H-1 to get exact cohort-amortized continuation cost for Day 0!
    fut_group_cost = list(group_ov)
    for t in range(1, h):
        for ca in day_active_asets[t]:
            for gid, ct in aset_by_t[ca][t]:
                if ct < fut_group_cost[gid]:
                    fut_group_cost[gid] = ct

    # Recompute exact plain curve V_plain_ssp[0..slots] holding future remaining caps fixed!
    rem_future_caps = [slots] + [ssp.cap[t] for t in range(1, h)]
    # Add back any plain jobs assigned on future days in `ssp`? No! `ssp.cap[t]` already subtracted
    # non-plain & multi-plain slots taken on days 1..H-1, so `rem_future_caps` is the EXACT capacity
    # available to size-1 plain jobs on days 1..H-1!
    v_plain_ssp, plain_jobs_at, fut_prices = _plain_ssp_curve(ssp_opts, rem_future_caps, h, slots)

    # Multi-slot plain closures eligible on Day 0, valued against their frozen future schedule
    mp_d0_items: list[tuple[int, int, str, tuple[tuple[str, tuple[Any, ...], str], ...]]] = []
    for mi, (dep_id, cl, ov, cmap) in enumerate(multi_plain_list):
        if 0 not in cmap or len(cl) > slots:
            continue
        w = len(cl)
        best_fut = ov
        for t in mp_open[mi]:
            if t > 0 and cmap[t] < best_fut:
                best_fut = cmap[t]
        if use_deferral_cap:
            for t, ct in cmap.items():
                if t > 0 and rem_future_caps[t] >= w:
                    cand = ct + w * fut_prices[t]
                    if cand < best_fut:
                        best_fut = cand
        val0 = best_fut - cmap[0]
        if val0 > 0:
            mp_d0_items.append((w, val0, dep_id, cl))

    # Convolve V_plain_ssp with Day-0 multi-slot plain closures via exact 0/1 Knapsack
    dp_plain_val = list(v_plain_ssp)
    dp_plain_pick: list[tuple[int, list[int]]] = [(s, []) for s in range(slots + 1)]
    for idx, (w, val0, _dep_id, _cl) in enumerate(mp_d0_items):
        for s in range(slots, w - 1, -1):
            nv = dp_plain_val[s - w] + val0
            if nv > dp_plain_val[s]:
                dp_plain_val[s] = nv
                base_s, base_list = dp_plain_pick[s - w]
                dp_plain_pick[s] = (base_s, base_list + [idx])

    # Build Day-0 candidate non-plain action-sets with TRUE deferral-capped continuation costs!
    d0_aids: list[int] = []
    d0_aset_val: dict[int, int] = {}
    d0_group_fut_by_aid: dict[int, dict[int, int]] = {}  # aid -> {gid: effective_fut_cost}
    for aid in range(n_a):
        if len(id_to_aset[aid]) > slots or not aset_by_t[aid][0]:
            continue
        # Compute per-gid Day-0 gain under frozen S_1..S_{H-1}
        g_map: dict[int, int] = {}
        tot_s_fut = 0
        for gid, c0 in aset_by_t[aid][0]:
            fc = fut_group_cost[gid]
            if fc > c0:
                g_map[gid] = fc
                tot_s_fut += fc - c0
        if tot_s_fut <= 0:
            continue

        # True deferral cap: cap Day-0 value by best future day t >= 1 we COULD defer it to!
        should_cap = use_deferral_cap and (symmetric_deferral or aid in day_active_asets[0])
        if should_cap:
            best_alt_val = tot_s_fut
            best_t = -1
            for t in range(1, h):
                m_t = sum(1 for a in id_to_aset[aid] if a not in day_acts[t])
                if m_t == 0:
                    continue
                if ssp.cap[t] < m_t:
                    continue
                alt_cost = m_t * fut_prices[t]
                for gid, c0 in aset_by_t[aid][0]:
                    fc = fut_group_cost[gid]
                    if fc <= c0:
                        continue
                    ct_val = fc
                    for g2, ct2 in aset_by_t[aid][t]:
                        if g2 == gid:
                            if ct2 < ct_val:
                                ct_val = ct2
                            break
                    alt_cost += ct_val - c0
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

    # Partition Day-0 action-sets into connected components sharing actions OR exposure groups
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

    # Pre-index Day-0 group costs per aid for fast evaluation
    d0_c0_map: dict[int, dict[int, int]] = {
        aid: {gid: c0 for gid, c0 in aset_by_t[aid][0]} for aid in d0_aids
    }

    dp_np_val = [0] * (slots + 1)
    dp_np_acts: list[set[tuple[str, str, tuple[Any, ...], str]]] = [set() for _ in range(slots + 1)]

    for comp_aids in comps.values():
        comp_best: dict[int, tuple[int, set[tuple[str, str, tuple[Any, ...], str]]]] = {}
        # Effective continuation cap per gid across this component (minimum across aids touching gid)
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
            w = len(id_to_aset[aid])
            comp_best[w] = (d0_aset_val[aid], set(id_to_aset[aid]))
        elif len(comp_aids) <= 8:
            # Exact subset DP over component (exact hub overlaps + cascades + multi-version!)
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
            # Fast incremental multi-seed greedy curve for large overlapping components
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

    # Exact budget split: k* = argmax_k [V_shared(k) + V_plain(slots - k)]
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

    return ctx.materialize_and_finish(sel_acts, sel_plains, closures, use_preventive=use_preventive)


# ---------------------------------------------------------------------------
# Benchmark Runner (Parallel across fresh seeds + world_3.audit() verification)
# ---------------------------------------------------------------------------

def h4_sym_defer(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return h4_hypergraph_budget_split(*args, symmetric_deferral=True, **kwargs)


def h4_no_defer(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return h4_hypergraph_budget_split(*args, use_deferral_cap=False, **kwargs)


def h4_no_prev(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return h4_hypergraph_budget_split(*args, use_preventive=False, **kwargs)


ALGORITHMS: dict[str, PlannerFn] = {
    "C0_start": P.baseline_starting_policy,
    "H1_myopic": h1_myopic_greedy,
    "H2_submod": h2_horizon_submodular,
    "H3_pareto_kp": h3_pareto_knapsack,
    "H4_hyper_bs": P.build_plan,
    "H4_sym": h4_sym_defer,
    "H4_nodefer": h4_no_defer,
    "H4_noprev": h4_no_prev,
}


def run_quarter(
    quarter: dict[str, Any],
    planner_fn: PlannerFn,
    do_audit: bool = True,
) -> dict[str, Any]:
    svc = LocalService3(planner_fn)
    w = world_3.World(quarter, svc, stage=3)
    w.play()
    if do_audit:
        world_3.audit(w)
    times = sorted(svc.plan_times_ms)
    p95 = times[min(len(times) - 1, int(0.95 * len(times)))] if times else 0.0
    mx = times[-1] if times else 0.0
    return {
        "loss": w.result.loss,
        "p95_ms": p95,
        "max_ms": mx,
        "mean_ms": statistics.mean(times) if times else 0.0,
    }


def _worker_run(args_tuple: tuple[str, str, int, bool, bool]) -> tuple[str, str, int, dict[str, Any]]:
    algo_name, profile, seed, is_largest, do_audit = args_tuple
    if is_largest:
        q = world_3.make_quarter(seed, profile=profile, **world_3.largest(profile))
    else:
        q = world_3.make_quarter(seed, profile=profile)
    res = run_quarter(q, ALGORITHMS[algo_name], do_audit=do_audit)
    return algo_name, profile, seed, res


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 multi-profile planner ablation & benchmark")
    parser.add_argument("--seeds", type=int, default=10, help="Fresh seeds per profile")
    parser.add_argument("--seed-base", type=int, default=3100, help="Starting fresh seed")
    parser.add_argument(
        "--algos",
        type=str,
        default="C0_start,H1_myopic,H2_submod,H3_pareto_kp,H4_hyper_bs",
        help="Comma-separated algorithms to benchmark",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--largest", action="store_true", help="Also run world_3.largest(profile)")
    parser.add_argument("--no-audit", action="store_true", help="Skip world_3.audit (fast search)")
    args = parser.parse_args()

    algo_names = [a.strip() for a in args.algos.split(",") if a.strip()]
    seeds = [args.seed_base + i for i in range(args.seeds)]
    do_audit = not args.no_audit

    tasks = [
        (algo, prof, s, False, do_audit)
        for prof in world_3.PROFILES
        for algo in algo_names
        for s in seeds
    ]

    results: dict[tuple[str, str, int], dict[str, Any]] = {}
    t_start = time.perf_counter()
    done_cnt = 0
    total_cnt = len(tasks)
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_run, t) for t in tasks]
            for fut in as_completed(futs):
                algo, prof, s, res = fut.result()
                results[(algo, prof, s)] = res
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == total_cnt:
                    print(
                        f"  [progress {done_cnt}/{total_cnt} quarters, {time.perf_counter()-t_start:.1f}s]",
                        flush=True,
                    )
    else:
        for task in tasks:
            algo, prof, s, res = _worker_run(task)
            results[(algo, prof, s)] = res
            done_cnt += 1

    print(
        f"=== Stage 3 Multi-Profile Ablation ({len(seeds)} fresh seeds/profile = "
        f"{len(seeds) * len(world_3.PROFILES)} quarters, audit={do_audit}, "
        f"wall={time.perf_counter() - t_start:.1f}s) ==="
    )
    header = (
        f"{'Algorithm':14s} | {'Profile':9s} | {'Mean Loss':>14s} | "
        f"{'ExpScore':>8s} | {'p95 ms':>7s} | {'max ms':>7s}"
    )
    print(header)
    print("-" * len(header))

    c0_name = "C0_start"
    for algo in algo_names:
        prof_scores: list[float] = []
        prof_losses: list[float] = []
        all_p95: list[float] = []
        all_max: list[float] = []
        for prof in world_3.PROFILES:
            losses = [results[(algo, prof, s)]["loss"] for s in seeds]
            p95s = [results[(algo, prof, s)]["p95_ms"] for s in seeds]
            maxs = [results[(algo, prof, s)]["max_ms"] for s in seeds]
            if c0_name in algo_names:
                q_scores = [
                    held.quarter_score(
                        results[(algo, prof, s)]["loss"],
                        results[(c0_name, prof, s)]["loss"],
                    )
                    for s in seeds
                ]
                mean_sc = statistics.mean(q_scores)
            else:
                mean_sc = 0.0
            prof_scores.append(mean_sc)
            prof_losses.append(statistics.mean(losses))
            all_p95.append(max(p95s))
            all_max.append(max(maxs))
            print(
                f"{algo:14s} | {prof:9s} | {statistics.mean(losses):14,.1f} | "
                f"{mean_sc:8.2f} | {max(p95s):7.2f} | {max(maxs):7.2f}"
            )
        print(
            f"{algo:14s} | {'MEAN_ALL':9s} | {statistics.mean(prof_losses):14,.1f} | "
            f"{statistics.mean(prof_scores):8.2f} | {max(all_p95):7.2f} | {max(all_max):7.2f}"
        )
        print("-" * len(header))

    if args.largest:
        print("\n=== Heavy-Scale Stress Test: world_3.largest(profile) (300 deps, 180d, 600 advs) ===")
        l_algos = ["H4_hyper_bs"] if "H4_hyper_bs" in algo_names else algo_names
        for prof in world_3.PROFILES:
            for algo in l_algos:
                algo, prof, s, res = _worker_run((algo, prof, args.seed_base + 999, True, True))
                print(
                    f"LARGEST {algo:14s} [{prof:9s}] seed={s} loss={res['loss']:,} "
                    f"mean={res['mean_ms']:.2f}ms p95={res['p95_ms']:.2f}ms "
                    f"max={res['max_ms']:.2f}ms AUDIT=OK",
                    flush=True,
                )


if __name__ == "__main__":
    main()
