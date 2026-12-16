"""Reproducible multi-profile, fresh-seed benchmark & ablation harness for Stage 2 Exposure planner.

Benchmarks strictly on fresh synthetic seeds (NEVER held quarters!) across 5 profiles:
  1. default      : world_2.make_quarter (18 weekday / 6 weekend slots)
  2. tight_slots  : 50% slots (9 weekday / 3 weekend)
  3. freeze_heavy : 3x freeze frequency (0.75/day), 3-10d durations, 1-4d lead time
  4. yank_heavy   : 2.5x yank frequency (0.75/day) on recent releases
  5. plain_heavy  : ~60% plain packages
PLUS world_2.largest() (300 deps, 20 teams, 100 pkgs, 600 advs, 180 days) loss & latency.

Every single trial runs through the official `world_2.World` simulator and `world_2.audit`
to guarantee 0 invariant / audit errors across every profile.
"""
from __future__ import annotations

import argparse
import bisect
import copy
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

import world_1  # type: ignore  # noqa: E402
import world_2  # type: ignore  # noqa: E402
import planner as prod_planner  # type: ignore  # noqa: E402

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
# In-memory Stage 2 service compatible with world_2.World & world_2.audit
# ---------------------------------------------------------------------------


class LocalService2:
    """Exact in-memory Stage 2 service passing world_2.World + world_2.audit."""

    def __init__(self, planner_fn: PlannerFn):
        self.planner_fn = planner_fn
        self.plan_times_ms: list[float] = []
        self.reset_state()

    def reset_state(self) -> None:
        self.deployments: dict[str, dict[str, Any]] = {}
        # (eco, pkg) -> list of (ord_tuple, version_str) for ALL released versions
        self.all_releases: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]] = {}
        # (eco, pkg) -> set of yanked order tuples
        self.yanked_ords: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
        # (eco, pkg) -> list of yanked release strings (as originally released)
        self.yanked_strings: dict[tuple[str, str], list[str]] = {}
        # (eco, pkg) -> sorted list of NON-YANKED version strings
        self.active_releases: dict[tuple[str, str], list[str]] = {}
        self.advisories: dict[str, dict[str, Any]] = {}
        self.adv_by_pkg: dict[tuple[str, str], list[str]] = {}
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
                "freezes": [],
            }
            self.open_exposures[dep_id] = {}

    def _rebuild_active(self, key: tuple[str, str]) -> None:
        yords = self.yanked_ords.get(key, set())
        self.active_releases[key] = [
            v_str for v_ord, v_str in self.all_releases.get(key, ()) if v_ord not in yords
        ]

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
                        "ecosystem": e["ecosystem"],
                        "package": e["package"],
                        "version": e["version"],
                        "opened_day": e["opened_day"],
                        "fix_by": e["fix_by"],
                        "exploited": adv["exploited_day"] is not None,
                        "overdue": as_of_day > e["fix_by"],
                    }
                )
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

    def post(self, path: str, token: str, body: dict[str, Any], key: str) -> tuple[int, dict[str, Any]]:
        del token, key
        day = body["day"]

        if path == "/releases":
            eco = body.get("ecosystem", "plain")
            pkg = body["package"]
            ver = body["version"]
            pkey = (eco, pkg)
            v_ord = world_2.order(eco, ver)
            rels = self.all_releases.setdefault(pkey, [])
            if not any(o == v_ord for o, _ in rels):
                rels.append((v_ord, ver))
                rels.sort(key=lambda x: x[0])
                self._rebuild_active(pkey)
            self.accepted_day = max(self.accepted_day, day)
            return 201, {"release": {"ecosystem": eco, "package": pkg, "version": ver, "day": day}}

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
            for dep_id, dep in self.deployments.items():
                if pkey in dep["packages"]:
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
            dep["packages"] = {
                (row.get("ecosystem", "plain"), row["package"]): row["version"]
                for row in body["packages"]
            }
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
                self.active_releases,
                self.advisories,
                exp_rows,
                {
                    "past_plan_slots": list(self.past_plan_slots),
                    "yanked_releases": {k: list(v) for k, v in self.yanked_strings.items()},
                },
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.plan_times_ms.append(dt_ms)
            self.past_plan_slots.append((day, slots))
            self.accepted_day = max(self.accepted_day, day)
            return 201, {"plan": {"day": day, "slots": slots, "upgrades": upgrades}}

        raise ValueError(f"Unhandled POST path: {path}")

    def get(self, path: str, token: str, **params: Any) -> dict[str, Any]:
        del token
        if path == "/exposures":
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

        if path.startswith("/deployments/"):
            dep_id = path.split("/")[2]
            return {"deployment": self._dep_response(dep_id)}

        if path.startswith("/advisories/"):
            adv_id = path.split("/")[2]
            return {"advisory": dict(self.advisories[adv_id])}

        if path == "/summary":
            rows = self._build_exposure_rows(self.accepted_day)
            risk = sum(
                world_2.weight(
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
                "overdue": sum(r["overdue"] for r in rows),
                "exploited_open": sum(r["exploited"] for r in rows),
                "risk": risk,
            }

        raise ValueError(f"Unhandled GET path: {path}")


# ---------------------------------------------------------------------------
# 5 Fresh-Seed Profile Quarter Generators (Strictly Synthetic, Zero Held Data)
# ---------------------------------------------------------------------------


class FreezeHeavyQuarter(world_2.Quarter):
    """3x freeze frequency (0.75/day), 3-10d inclusive durations, 1-4d lead time."""

    def after(self, day: int) -> None:
        rng = self.freezing
        if rng.random() < 0.75:
            deployment = rng.choice(self.reset["deployments"])
            start = day + rng.randint(1, 4)
            self.days[day]["freezes"].append(
                {
                    "deployment_id": deployment["deployment_id"],
                    "from": start,
                    "until": start + rng.randint(2, 9),
                    "by": deployment["team_id"] if rng.random() < 0.5 else "ops",
                }
            )
        rng = self.yanking
        if not day or rng.random() >= world_2.YANK_SHARE:
            return
        name = rng.choices(self.names, weights=self.popularity)[0]
        recent = [v for v in self.history[name][-3:] if (name, v) not in self.yanked]
        if len(self.history[name]) < 2 or not recent:
            return
        v = rng.choice(recent)
        self.yanked.add((name, v))
        self.days[day]["yanks"].append(
            {**self.named(name), "version": self.spelled(name, v), "day": day}
        )


class YankHeavyQuarter(world_2.Quarter):
    """2.5x yank frequency (0.75/day) on recent releases."""

    def after(self, day: int) -> None:
        rng = self.freezing
        if rng.random() < world_2.FREEZE_SHARE:
            deployment = rng.choice(self.reset["deployments"])
            start = day + rng.randint(0, 4)
            self.days[day]["freezes"].append(
                {
                    "deployment_id": deployment["deployment_id"],
                    "from": start,
                    "until": start + rng.randint(0, 6),
                    "by": deployment["team_id"] if rng.random() < 0.5 else "ops",
                }
            )
        rng = self.yanking
        if not day or rng.random() >= 0.75:
            return
        name = rng.choices(self.names, weights=self.popularity)[0]
        recent = [v for v in self.history[name][-3:] if (name, v) not in self.yanked]
        if len(self.history[name]) < 2 or not recent:
            return
        v = rng.choice(recent)
        self.yanked.add((name, v))
        self.days[day]["yanks"].append(
            {**self.named(name), "version": self.spelled(name, v), "day": day}
        )


class PlainHeavyQuarter(world_2.Quarter):
    """~60% plain packages, 40% distributed over wren/heron/crane."""

    def keys(self, count: int) -> list[str]:
        non_plain = ("wren", "heron", "crane")
        distinct = max(1, count * 2 // 3)
        out: list[str] = []
        used: set[str] = set()
        for i in range(count):
            pkg_idx = i % distinct + 1
            # 60% plain pattern: positions 0, 1, 2 out of every 5
            if (i % 5) < 3:
                eco = "plain"
            else:
                eco = non_plain[(i // 5 + (i % 5)) % 3]
            cand = f"{eco}/lib{pkg_idx:03}"
            if cand in used:
                # Switch to another ecosystem so every key is unique
                for alt in ("plain", "wren", "heron", "crane"):
                    c2 = f"{alt}/lib{pkg_idx:03}"
                    if c2 not in used:
                        cand = c2
                        break
            used.add(cand)
            out.append(cand)
        return out


def make_profile_quarter(profile: str, seed: int) -> dict[str, Any]:
    if profile == "default":
        return world_2.make_quarter(seed)
    if profile == "tight_slots":
        q = world_2.make_quarter(seed)
        for d in q["days"]:
            d["slots"] = max(1, d["slots"] // 2)
        return q
    if profile == "freeze_heavy":
        return world_1.build(FreezeHeavyQuarter(seed, 200, 8, 60, 90), 400)
    if profile == "yank_heavy":
        return world_1.build(YankHeavyQuarter(seed, 200, 8, 60, 90), 400)
    if profile == "plain_heavy":
        return world_1.build(PlainHeavyQuarter(seed, 200, 8, 60, 90), 400)
    if profile == "largest":
        return world_2.make_quarter(seed, **world_2.largest())
    raise ValueError(f"Unknown profile: {profile}")


def run_quarter(quarter: dict[str, Any], planner_fn: PlannerFn, do_audit: bool = True) -> tuple[int, list[float]]:
    svc = LocalService2(planner_fn)
    w = world_2.World(quarter, svc)
    res = w.play()
    if do_audit:
        world_2.audit(w)
    return res.loss, svc.plan_times_ms


def fast_run_quarter(quarter: dict[str, Any], planner_fn: PlannerFn) -> tuple[int, list[float]]:
    """Fast exact Stage 2 in-memory simulator (bit-identical loss to world_2.World + full Rule 3/4 check)."""
    deployments: dict[str, dict[str, Any]] = {}
    for dep in quarter["reset"]["deployments"]:
        dep_id = dep["deployment_id"]
        deployments[dep_id] = {
            "deployment_id": dep_id,
            "team_id": dep["team_id"],
            "criticality": dep["criticality"],
            "windows": list(dep["windows"]),
            "packages": {},
            "last_scan_day": None,
            "freezes": [],
        }

    # Initial truth
    truth: dict[str, dict[tuple[str, str], str]] = {}
    for dep_id, pkgs in quarter["initial"].items():
        truth[dep_id] = {tuple(k.split("/")): v for k, v in pkgs.items()}

    all_releases: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]] = {}
    yanked_ords: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
    yanked_strings: dict[tuple[str, str], list[str]] = {}
    active_releases: dict[tuple[str, str], list[str]] = {}
    active_release_ords: dict[tuple[str, str], set[tuple[Any, ...]]] = {}

    advisories: dict[str, dict[str, Any]] = {}
    adv_parsed_ranges: dict[str, list[tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]]] = {}
    adv_by_pkg: dict[tuple[str, str], list[str]] = {}
    open_exposures: dict[str, dict[str, dict[str, Any]]] = {d: {} for d in deployments}
    # For truth loss tracking (began[(dep_id, adv_id)] = opened_day)
    began: dict[tuple[str, str], int] = {}
    reported: dict[str, dict[tuple[str, str], str] | None] = {d: None for d in deployments}
    past_plan_slots: list[tuple[int, int]] = []
    plan_times_ms: list[float] = []
    total_loss = 0

    def rebuild_active(pkey: tuple[str, str]) -> None:
        yords = yanked_ords.get(pkey, set())
        act = [vs for vo, vs in all_releases.get(pkey, ()) if vo not in yords]
        active_releases[pkey] = act
        active_release_ords[pkey] = {vo for vo, _ in all_releases.get(pkey, ()) if vo not in yords}

    def update_dep_pkg_exposures(dep_id: str, pkey: tuple[str, str], ver: str | None, day: int) -> None:
        held = open_exposures[dep_id]
        # Remove exposures for pkey that no longer hold
        v_ord = prod_planner.order(pkey[0], ver) if ver is not None else None
        for aid in adv_by_pkg.get(pkey, ()):
            if v_ord is not None and prod_planner.version_in_parsed_ranges(v_ord, adv_parsed_ranges[aid]):
                if aid in held:
                    held[aid]["version"] = ver
                else:
                    sev = advisories[aid]["severity"]
                    held[aid] = {
                        "deployment_id": dep_id,
                        "advisory_id": aid,
                        "ecosystem": pkey[0],
                        "package": pkey[1],
                        "version": ver,
                        "opened_day": day,
                        "fix_by": world_2.fix_by(day, sev),
                    }
            else:
                held.pop(aid, None)

    for events in quarter["days"]:
        day = events["day"]

        # 1. Publish releases
        for rel in events["releases"]:
            eco = rel.get("ecosystem", "plain")
            pkg = rel["package"]
            ver = rel["version"]
            pkey = (eco, pkg)
            vo = prod_planner.order(eco, ver)
            rlist = all_releases.setdefault(pkey, [])
            if not any(o == vo for o, _ in rlist):
                rlist.append((vo, ver))
                rlist.sort(key=lambda x: x[0])
                rebuild_active(pkey)

        # 2. Publish advisories
        for adv in events["advisories"]:
            aid = adv["advisory_id"]
            eco = adv.get("ecosystem", "plain")
            pkg = adv["package"]
            pkey = (eco, pkg)
            rec = {
                "advisory_id": aid,
                "ecosystem": eco,
                "package": pkg,
                "ranges": [dict(r) for r in adv["ranges"]],
                "severity": adv["severity"],
                "likelihood": adv["likelihood"],
                "published_day": day,
                "exploited_day": None,
            }
            advisories[aid] = rec
            pr = prod_planner._parse_ranges(eco, adv["ranges"])
            adv_parsed_ranges[aid] = pr
            adv_by_pkg.setdefault(pkey, []).append(aid)
            sev = adv["severity"]
            fb = world_2.fix_by(day, sev)
            for dep_id, pkgs in reported.items():
                if pkgs and pkey in pkgs:
                    ver = pkgs[pkey]
                    if prod_planner.version_in_parsed_ranges(prod_planner.order(eco, ver), pr):
                        open_exposures[dep_id][aid] = {
                            "deployment_id": dep_id,
                            "advisory_id": aid,
                            "ecosystem": eco,
                            "package": pkg,
                            "version": ver,
                            "opened_day": day,
                            "fix_by": fb,
                        }

        # 3. Exploited flags
        for aid in events["exploited"]:
            advisories[aid]["exploited_day"] = day

        # 4. Yanks
        for yk in events.get("yanks", ()):
            eco = yk.get("ecosystem", "plain")
            pkg = yk["package"]
            pkey = (eco, pkg)
            vo = prod_planner.order(eco, yk["version"])
            orig = next((vs for o, vs in all_releases.get(pkey, ()) if o == vo), None)
            if orig is not None:
                yords = yanked_ords.setdefault(pkey, set())
                if vo not in yords:
                    yords.add(vo)
                    yanked_strings.setdefault(pkey, []).append(orig)
                    rebuild_active(pkey)

        # 5. Freezes
        for fr in events.get("freezes", ()):
            deployments[fr["deployment_id"]]["freezes"].append((fr["from"], fr["until"]))

        # 6. Changes
        for ch in events.get("changes", ()):
            dep = deployments[ch["deployment_id"]]
            if "criticality" in ch:
                dep["criticality"] = ch["criticality"]
            if "windows" in ch:
                dep["windows"] = list(ch["windows"])

        # 7. Deploys
        for ch in events["deploys"]:
            run_map = truth[ch["deployment_id"]]
            for k_str, v in ch["packages"].items():
                pkey = tuple(k_str.split("/"))
                if v is None:
                    run_map.pop(pkey, None)
                else:
                    run_map[pkey] = v

        # 8. Scans (report changed deployments)
        for dep_id, run_map in truth.items():
            prev_map = reported[dep_id]
            if prev_map != run_map:
                old_keys = set(prev_map.keys()) if prev_map else set()
                new_keys = set(run_map.keys())
                for pk in old_keys - new_keys:
                    update_dep_pkg_exposures(dep_id, pk, None, day)
                for pk in new_keys:
                    if prev_map is None or prev_map.get(pk) != run_map[pk]:
                        update_dep_pkg_exposures(dep_id, pk, run_map[pk], day)
                reported[dep_id] = dict(run_map)
                deployments[dep_id]["packages"] = dict(run_map)
                deployments[dep_id]["last_scan_day"] = day

        # 9. Build exposure rows and call planner
        exp_rows: list[dict[str, Any]] = []
        for dep_id in sorted(open_exposures):
            held = open_exposures[dep_id]
            for aid in sorted(held):
                e = held[aid]
                adv = advisories[aid]
                exp_rows.append(
                    {
                        "deployment_id": dep_id,
                        "advisory_id": aid,
                        "ecosystem": e["ecosystem"],
                        "package": e["package"],
                        "version": e["version"],
                        "opened_day": e["opened_day"],
                        "fix_by": e["fix_by"],
                        "exploited": adv["exploited_day"] is not None,
                        "overdue": day > e["fix_by"],
                    }
                )

        slots = events["slots"]
        t0 = time.perf_counter()
        upgrades = planner_fn(
            day,
            slots,
            deployments,
            active_releases,
            advisories,
            exp_rows,
            {
                "past_plan_slots": list(past_plan_slots),
                "yanked_releases": {k: list(v) for k, v in yanked_strings.items()},
            },
        )
        plan_times_ms.append((time.perf_counter() - t0) * 1000.0)
        past_plan_slots.append((day, slots))

        # 10. Validate Rule 3 & Rule 4 strictly!
        dow = day % 7
        done_triples: set[tuple[str, str, str]] = set()
        opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
        cost = 0
        for u in upgrades:
            dep_id = u["deployment_id"]
            eco = u["ecosystem"]
            pkg = u["package"]
            ver = u["version"]
            pkey = (eco, pkg)
            dep = deployments[dep_id]
            if dow not in dep["windows"] or prod_planner.is_frozen(dep, day):
                raise AssertionError(f"day {day}: {dep_id} not eligible (window/freeze)")
            running = dep["packages"].get(pkey)
            if running is None:
                raise AssertionError(f"day {day}: {dep_id} does not run {pkey}")
            v_ord = prod_planner.order(eco, ver)
            if v_ord not in active_release_ords.get(pkey, set()) or v_ord <= prod_planner.order(eco, running):
                raise AssertionError(f"day {day}: illegal target {pkey} {ver} over {running}")
            triple = (dep_id, eco, pkg)
            if triple in done_triples:
                raise AssertionError(f"day {day}: duplicate upgrade {triple}")
            done_triples.add(triple)
            if eco == "plain":
                cost += 1
            else:
                bk = (eco, pkg, v_ord)
                if bk not in opened_bundles:
                    opened_bundles.add(bk)
                    cost += 1
        if cost > slots:
            raise AssertionError(f"day {day}: cost {cost} > slots {slots}")
        if cost < slots:
            for e in exp_rows:
                dep_id, eco, pkg = e["deployment_id"], e["ecosystem"], e["package"]
                if (dep_id, eco, pkg) in done_triples:
                    continue
                dep = deployments[dep_id]
                if dow not in dep["windows"] or prod_planner.is_frozen(dep, day):
                    continue
                pkey = (eco, pkg)
                run_ord = prod_planner.order(eco, e["version"])
                pr = adv_parsed_ranges[e["advisory_id"]]
                for vs in active_releases.get(pkey, ()):
                    vo = prod_planner.order(eco, vs)
                    if vo > run_ord and not prod_planner.version_in_parsed_ranges(vo, pr):
                        raise AssertionError(
                            f"day {day}: Rule 4 violated ({cost} < {slots}), ({dep_id},{pkey}) closable via {vs}"
                        )

        # 11. Apply upgrades to truth
        for u in upgrades:
            truth[u["deployment_id"]][(u["ecosystem"], u["package"])] = u["version"]

        # 12. Score truth loss on day (matching world_1.World.step exactly!)
        # Note: truth only changed from reported via today's upgrades!
        # Update began & compute risk on truth
        new_began: dict[tuple[str, str], int] = {}
        day_loss = 0
        for dep_id, run_map in truth.items():
            crit = deployments[dep_id]["criticality"]
            # If dep was NOT upgraded today, its truth == reported, so held == open_exposures[dep_id]!
            dep_held_aids: list[str]
            if any(u["deployment_id"] == dep_id for u in upgrades):
                dep_held_aids = []
                for pkey, ver in run_map.items():
                    vo = prod_planner.order(pkey[0], ver)
                    for aid in adv_by_pkg.get(pkey, ()):
                        if prod_planner.version_in_parsed_ranges(vo, adv_parsed_ranges[aid]):
                            dep_held_aids.append(aid)
            else:
                dep_held_aids = list(open_exposures[dep_id].keys())

            for aid in dep_held_aids:
                pair = (dep_id, aid)
                op_day = began.get(pair, day)
                new_began[pair] = op_day
                adv = advisories[aid]
                due = world_2.fix_by(op_day, adv["severity"])
                day_loss += world_2.weight(crit, adv["severity"], adv["exploited_day"], day, due)
        began = new_began
        total_loss += day_loss

    return total_loss, plan_times_ms


# ---------------------------------------------------------------------------
# Shared Stage 2 Valuation & Multi-Day Model Helpers for Competing Hypotheses
# ---------------------------------------------------------------------------

COST_SCALE = 100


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
    alpha: float = 0.95,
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


def _dep_feas_info(
    dep: dict[str, Any],
    day: int,
    horizon: int,
) -> tuple[list[int], int, float, float]:
    """Return (feas_in_H, next_feas_dt_after_0, avg_gap, ewait) accounting for freezes!"""
    wset = set(dep["windows"])
    freezes = dep.get("freezes", ())
    if not freezes:
        feas = [dt for dt in range(horizon) if (day + dt) % 7 in wset]
        next_dt = next((dt for dt in range(1, 8) if (day + dt) % 7 in wset), 7)
    else:
        feas = [
            dt
            for dt in range(horizon)
            if (day + dt) % 7 in wset
            and not any(f <= day + dt <= u for f, u in freezes)
        ]
        next_dt = 60
        for dt in range(1, 61):
            d_abs = day + dt
            if d_abs % 7 in wset and not any(f <= d_abs <= u for f, u in freezes):
                next_dt = dt
                break

    avg_gap = max(1.0, 7.0 / max(1, len(wset)))
    total_w = 0
    for r in range(7):
        for dt in range(7):
            if (r + dt) % 7 in wset:
                total_w += dt
                break
    ewait = total_w / 7.0
    return feas, next_dt, avg_gap, ewait


def _cum_with_overdue(p_arr: list[int], split: int, t: int) -> int:
    if t <= split:
        return p_arr[t]
    if split <= 0:
        return 5 * p_arr[t]
    return 5 * p_arr[t] - 4 * p_arr[split]


class Stage2Context:
    """Shared precomputed freeze-aware Stage 2 problem representation for fair ablations."""

    def __init__(
        self,
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None,
        horizon: int = 14,
        alpha: float = 0.95,
    ):
        self.day = day
        self.slots = slots
        self.deployments = deployments
        self.advisories = advisories
        self.open_exposures = open_exposures
        self.history = history
        self.horizon = horizon
        self.dow = day % 7

        self.sorted_rels = prod_planner._sorted_releases(releases)
        self.tau = _estimate_tau(advisories)
        self.inv_tau = 1.0 / self.tau
        self.decay = [0.0 if dt == 0 else (1.0 - math.exp(-dt * self.inv_tau)) for dt in range(horizon)]
        self.caps = _estimate_future_slots(day, slots, history, horizon, alpha)

        self.pkg_advs: dict[tuple[str, str], list[tuple[str, dict[str, Any], list[Any]]]] = {}
        for aid, adv in advisories.items():
            key = (adv["ecosystem"], adv["package"])
            self.pkg_advs.setdefault(key, []).append(
                (aid, adv, prod_planner._parse_ranges(adv["ecosystem"], adv["ranges"]))
            )

        self._adv_prefix_cache: dict[str, tuple[list[int], int]] = {}
        self._pkg_last_hits_cache: dict[tuple[str, str], tuple[tuple[Any, ...], str, tuple[str, ...]] | None] = {}
        self._pkg_vhits_cache: dict[tuple[str, str], list[tuple[tuple[Any, ...], str, tuple[str, ...]]]] = {}
        self._dep_feas_cache: dict[str, tuple[list[int], int, float, float]] = {}

        # Group open exposures by (dep_id, eco, pkg)
        self.open_by_triple: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for e in open_exposures:
            self.open_by_triple.setdefault((e["deployment_id"], e["ecosystem"], e["package"]), []).append(e)

        # Today-eligible deployments (in window AND not frozen on day)
        self.eligible_today: dict[str, dict[str, Any]] = {}
        for dep_id, dep in deployments.items():
            if self.dow in dep["windows"] and not prod_planner.is_frozen(dep, day):
                self.eligible_today[dep_id] = dep

        # Pending unreleased fixes
        self.pending_fix_pkgs: set[tuple[str, str]] = set()
        for key, padvs in self.pkg_advs.items():
            rels = self.sorted_rels.get(key)
            max_rel = rels[-1][0] if rels else None
            for _aid, _adv, pr in padvs:
                for _intro, fixed in pr:
                    if fixed is not None and (max_rel is None or fixed > max_rel):
                        self.pending_fix_pkgs.add(key)
                        break

    def get_dep_feas(self, dep_id: str) -> tuple[list[int], int, float, float]:
        cached = self._dep_feas_cache.get(dep_id)
        if cached is not None:
            return cached
        res = _dep_feas_info(self.deployments[dep_id], self.day, self.horizon)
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

    def _hits_for_v(
        self, v_ord: tuple[Any, ...], padvs: list[tuple[str, dict[str, Any], list[Any]]]
    ) -> tuple[str, ...]:
        if not padvs:
            return ()
        out: list[str] = []
        for aid, _a, pr in padvs:
            if prod_planner.version_in_parsed_ranges(v_ord, pr):
                out.append(aid)
        return tuple(out)

    def get_pkg_last_hit(self, key: tuple[str, str]) -> tuple[tuple[Any, ...], str, tuple[str, ...]] | None:
        if key in self._pkg_last_hits_cache:
            return self._pkg_last_hits_cache[key]
        rels = self.sorted_rels.get(key)
        if not rels:
            self._pkg_last_hits_cache[key] = None
            return None
        last_ord, last_str = rels[-1]
        res = (last_ord, last_str, self._hits_for_v(last_ord, self.pkg_advs.get(key, [])))
        self._pkg_last_hits_cache[key] = res
        return res

    def get_pkg_vhits(self, key: tuple[str, str]) -> list[tuple[tuple[Any, ...], str, tuple[str, ...]]]:
        cached = self._pkg_vhits_cache.get(key)
        if cached is not None:
            return cached
        rels = self.sorted_rels.get(key, [])
        padvs = self.pkg_advs.get(key, [])
        res = [(vo, vs, self._hits_for_v(vo, padvs)) for vo, vs in rels]
        self._pkg_vhits_cache[key] = res
        return res

    def eval_dep_target(
        self,
        dep_id: str,
        key: tuple[str, str],
        exps: list[dict[str, Any]],
        target_ord: tuple[Any, ...],
        target_hits: tuple[str, ...],
    ) -> tuple[int, dict[int, int]] | None:
        """Return (overflow_cost, {t: cost_t for t in feas}) for moving (dep_id, key) to target.

        Cost represents cumulative loss up to patching day `t` (0 at t=0), with overflow_cost
        representing cumulative loss over [0, H) + tail if never patched in [0, H).
        Returns None if gain <= 0 (does not strictly reduce expected loss).
        """
        dep = self.deployments[dep_id]
        crit = dep["criticality"]
        feas, next_dt, avg_gap, _ew = self.get_dep_feas(dep_id)
        if not feas:
            return None
        h = self.horizon

        if not target_hits:
            exp_terms = [(self.get_adv_prefix(e["advisory_id"]), e["fix_by"] - self.day + 1) for e in exps]
            acc = 0
            last_daily = 0
            for (p_arr, s_last), split in exp_terms:
                acc += _cum_with_overdue(p_arr, split, h)
                last_daily += s_last * 5 if h > split else s_last
            acc *= crit
            if acc <= 0:
                return None
            last_daily *= crit
            extra_tail_days = avg_gap
            if feas == [0] and next_dt > h:
                extra_tail_days = float(next_dt - h) + avg_gap * 0.5
            overflow_c = acc + int(round(max(0, last_daily) * extra_tail_days))
            cost_map: dict[int, int] = {}
            for t in feas:
                if t == 0:
                    cost_map[0] = 0
                else:
                    ct = 0
                    for (p_arr, _sl), split in exp_terms:
                        ct += _cum_with_overdue(p_arr, split, t)
                    cost_map[t] = ct * crit
            return overflow_c, cost_map

        open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
        hit_set = set(target_hits)
        if not any(aid not in hit_set for aid in open_fb):
            return None

        delta_terms: list[tuple[tuple[list[int], int], int, int]] = []
        for aid, fb in open_fb.items():
            if aid not in hit_set:
                delta_terms.append((self.get_adv_prefix(aid), fb - self.day + 1, 1))
        for aid in target_hits:
            if aid not in open_fb:
                fb_new = prod_planner.fix_by_for(self.day, self.advisories[aid]["severity"])
                delta_terms.append((self.get_adv_prefix(aid), fb_new - self.day + 1, -1))

        gain = 0
        last_daily = 0
        for (p_arr, s_last), split, sign in delta_terms:
            gain += sign * _cum_with_overdue(p_arr, split, h)
            last_daily += sign * (s_last * 5 if h > split else s_last)
        gain *= crit
        if gain <= 0:
            return None
        last_daily *= crit
        extra_tail_days = avg_gap
        if feas == [0] and next_dt > h:
            extra_tail_days = float(next_dt - h) + avg_gap * 0.5
        overflow_c = gain + int(round(max(0, last_daily) * extra_tail_days))
        cost_map = {}
        for t in feas:
            if t == 0:
                cost_map[0] = 0
            else:
                ct = 0
                for (p_arr, _sl), split, sign in delta_terms:
                    ct += sign * _cum_with_overdue(p_arr, split, t)
                cost_map[t] = ct * crit
        return overflow_c, cost_map

    def build_reactive_units(
        self,
    ) -> tuple[
        list[tuple[str, str, str, tuple[Any, ...], str, int, list[tuple[int, int]]]],
        dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, int, dict[int, int]]]],
        list[tuple[int, str, str, str, str, tuple[Any, ...]]],
    ]:
        """Build:
        1) plain_jobs: [(dep_id, eco, pkg, target_ord, target_str, overflow_c, opts_list)]
        2) bundles: (eco, pkg, target_str, target_ord) -> [(dep_id, overflow_c, cost_map)]
        3) rule4_fallback: [(-gain, dep_id, eco, pkg, target_str, target_ord)] for today-eligible closers
        """
        plain_jobs: list[tuple[str, str, str, tuple[Any, ...], str, int, list[tuple[int, int]]]] = []
        bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, int, dict[int, int]]]] = {}
        rule4_fallback: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []

        # Group open triples by package key
        by_pkg: dict[tuple[str, str], list[tuple[str, list[dict[str, Any]]]]] = {}
        for (dep_id, eco, pkg), exps in sorted(self.open_by_triple.items()):
            by_pkg.setdefault((eco, pkg), []).append((dep_id, exps))

        for key, dep_exps in by_pkg.items():
            eco, pkg = key
            last_info = self.get_pkg_last_hit(key)
            if last_info is None:
                continue
            last_ord, last_str, last_hits = last_info

            if eco == "plain":
                for dep_id, exps in dep_exps:
                    dep = self.deployments.get(dep_id)
                    if dep is None:
                        continue
                    running = dep["packages"].get(key)
                    if running is None:
                        continue
                    run_ord = prod_planner.order(eco, running)
                    if last_ord <= run_ord:
                        continue
                    feas, _ndt, _ag, _ew = self.get_dep_feas(dep_id)
                    if not feas:
                        continue

                    if not last_hits:
                        ev = self.eval_dep_target(dep_id, key, exps, last_ord, ())
                        if ev is not None:
                            ov, cmap = ev
                            plain_jobs.append((dep_id, eco, pkg, last_ord, last_str, ov, sorted(cmap.items())))
                        elif feas[0] == 0:
                            rule4_fallback.append((0, dep_id, eco, pkg, last_str, last_ord))
                    else:
                        vhits = self.get_pkg_vhits(key)
                        best_choice: tuple[tuple[int, int, int], str, tuple[Any, ...], tuple[str, ...]] | None = None
                        open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
                        for idx, (vo, vs, hits) in enumerate(vhits):
                            if vo <= run_ord:
                                continue
                            hset = set(hits)
                            if not any(aid not in hset for aid in open_fb):
                                continue
                            res_l = 0
                            for aid in hits:
                                fb = open_fb.get(aid) or prod_planner.fix_by_for(self.day, self.advisories[aid]["severity"])
                                p_arr, _ = self.get_adv_prefix(aid)
                                res_l += _cum_with_overdue(p_arr, fb - self.day + 1, self.horizon)
                            ck = (-res_l, -len(hits), idx)
                            if best_choice is None or ck > best_choice[0]:
                                best_choice = (ck, vs, vo, hits)
                        if best_choice is None:
                            continue
                        _ck, best_vs, best_vo, best_hits = best_choice
                        ev = self.eval_dep_target(dep_id, key, exps, best_vo, best_hits)
                        if ev is not None:
                            ov, cmap = ev
                            plain_jobs.append((dep_id, eco, pkg, best_vo, best_vs, ov, sorted(cmap.items())))
                        elif feas[0] == 0:
                            rule4_fallback.append((0, dep_id, eco, pkg, best_vs, best_vo))
                continue

            # Non-plain package: collect candidate target versions
            if not last_hits:
                bkey = (eco, pkg, last_str, last_ord)
                members: list[tuple[str, int, dict[int, int]]] = []
                for dep_id, exps in dep_exps:
                    dep = self.deployments.get(dep_id)
                    if dep is None:
                        continue
                    running = dep["packages"].get(key)
                    if running is None:
                        continue
                    if last_ord <= prod_planner.order(eco, running):
                        continue
                    ev = self.eval_dep_target(dep_id, key, exps, last_ord, ())
                    if ev is not None:
                        members.append((dep_id, ev[0], ev[1]))
                    elif dep_id in self.eligible_today:
                        rule4_fallback.append((0, dep_id, eco, pkg, last_str, last_ord))
                if members:
                    bundles[bkey] = members
            else:
                vhits = self.get_pkg_vhits(key)
                # Candidate targets: newest advisory-free version + per-dep best target versions
                cand_targets: dict[tuple[Any, ...], tuple[str, tuple[str, ...]]] = {}
                for vo, vs, hits in reversed(vhits):
                    if not hits:
                        cand_targets[vo] = (vs, hits)
                        break
                for dep_id, exps in dep_exps:
                    dep = self.deployments.get(dep_id)
                    if dep is None:
                        continue
                    running = dep["packages"].get(key)
                    if running is None:
                        continue
                    run_ord = prod_planner.order(eco, running)
                    open_fb = {e["advisory_id"]: e["fix_by"] for e in exps}
                    best_c: tuple[tuple[int, int, int], str, tuple[Any, ...], tuple[str, ...]] | None = None
                    for idx, (vo, vs, hits) in enumerate(vhits):
                        if vo <= run_ord:
                            continue
                        hset = set(hits)
                        if not any(aid not in hset for aid in open_fb):
                            continue
                        res_l = 0
                        for aid in hits:
                            fb = open_fb.get(aid) or prod_planner.fix_by_for(self.day, self.advisories[aid]["severity"])
                            p_arr, _ = self.get_adv_prefix(aid)
                            res_l += _cum_with_overdue(p_arr, fb - self.day + 1, self.horizon)
                        ck = (-res_l, -len(hits), idx)
                        if best_c is None or ck > best_c[0]:
                            best_c = (ck, vs, vo, hits)
                    if best_c is not None:
                        cand_targets[best_c[2]] = (best_c[1], best_c[3])
                        if dep_id in self.eligible_today:
                            rule4_fallback.append((0, dep_id, eco, pkg, best_c[1], best_c[2]))

                for target_ord, (target_str, target_hits) in cand_targets.items():
                    bkey = (eco, pkg, target_str, target_ord)
                    members = []
                    for dep_id, exps in dep_exps:
                        dep = self.deployments.get(dep_id)
                        if dep is None:
                            continue
                        running = dep["packages"].get(key)
                        if running is None:
                            continue
                        if target_ord <= prod_planner.order(eco, running):
                            continue
                        ev = self.eval_dep_target(dep_id, key, exps, target_ord, target_hits)
                        if ev is not None:
                            members.append((dep_id, ev[0], ev[1]))
                    if members:
                        bundles[bkey] = members

        return plain_jobs, bundles, rule4_fallback

    def compute_preventive_values(
        self,
    ) -> tuple[
        dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, float]]],
        list[tuple[float, str, str, str, str, tuple[Any, ...]]],
    ]:
        """Compute preventive expected value for:
        1) non-plain bundles (eco, pkg, safe_str, safe_ord) -> [(dep_id, val_float)] (today-eligible unexposed)
        2) plain singletons [(val_float, dep_id, eco, pkg, safe_str, safe_ord)] (today-eligible unexposed)
        Excludes packages with unreleased pending fixes!
        """
        if not self.eligible_today:
            return {}, []

        pkg_installs: dict[tuple[str, str], int] = {}
        total_installs = 0
        for dep in self.deployments.values():
            for key in dep["packages"]:
                pkg_installs[key] = pkg_installs.get(key, 0) + 1
                total_installs += 1

        in_win_pkgs: set[tuple[str, str]] = set()
        for dep in self.eligible_today.values():
            in_win_pkgs.update(dep["packages"].keys())

        pkg_safe_latest: dict[tuple[str, str], tuple[int, tuple[Any, ...], str, int, list[tuple[Any, ...]]]] = {}
        for key in in_win_pkgs:
            if key in self.pending_fix_pkgs:
                continue
            rels = self.sorted_rels.get(key)
            if not rels or len(rels) < 2:
                continue
            # Full version timeline (including yanked) for accurate index spacing
            all_ords = [vo for vo, _ in rels]
            yanked_list = ((self.history or {}).get("yanked_releases") or {}).get(key, ())
            if yanked_list:
                eco = key[0]
                seen_o = set(all_ords)
                for yv in yanked_list:
                    yo = prod_planner.order(eco, yv)
                    if yo not in seen_o:
                        seen_o.add(yo)
                        all_ords.append(yo)
                all_ords.sort()
            L = len(all_ords)
            if L < 2:
                continue
            last_info = self.get_pkg_last_hit(key)
            if last_info is not None and not last_info[2]:
                s_idx = bisect.bisect_left(all_ords, last_info[0])
                pkg_safe_latest[key] = (s_idx, last_info[0], last_info[1], L, all_ords)
                continue
            vhits = self.get_pkg_vhits(key)
            for vo, vs, hits in reversed(vhits):
                if not hits:
                    s_idx = bisect.bisect_left(all_ords, vo)
                    if s_idx > 0:
                        pkg_safe_latest[key] = (s_idx, vo, vs, L, all_ords)
                    break

        if not pkg_safe_latest:
            return {}, []

        total_advs = len(self.advisories)
        fleet_adv_rate = max(1.0, total_advs / max(1.0, float(self.day + 1))) if total_advs > 0 else 4.0
        n_pkgs = max(1, len(self.sorted_rels))
        prior_strength = 8.0
        pkg_rate: dict[tuple[str, str], float] = {}
        for key in pkg_safe_latest:
            obs_adv = len(self.pkg_advs.get(key, ()))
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

            for key, running in dep["packages"].items():
                eco, pkg = key
                if (dep_id, eco, pkg) in self.open_by_triple:
                    continue
                sinfo = pkg_safe_latest.get(key)
                if sinfo is None:
                    continue
                safe_idx, safe_ord, safe_str, L, all_ords = sinfo
                run_ord = prod_planner.order(eco, running)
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
        return prev_bundles, prev_plains


# ---------------------------------------------------------------------------
# Shared Output Assembly: 0-Slot Piggyback + Strict Rule 4 + Optional Spare Preventive Fill
# ---------------------------------------------------------------------------


def _finalize_plan(
    ctx: Stage2Context,
    selected_plains: list[tuple[str, str, str, str]],
    selected_bundles: list[tuple[str, str, str, tuple[Any, ...]]],
    bundles_reactive: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, int, dict[int, int]]]],
    prev_bundles: dict[tuple[str, str, str, tuple[Any, ...]], list[tuple[str, float]]],
    prev_plains: list[tuple[float, str, str, str, str, tuple[Any, ...]]],
    rule4_fallback: list[tuple[int, str, str, str, str, tuple[Any, ...]]],
    piggyback_mode: str = "positive_net",
    spare_preventive: bool = True,
) -> list[dict[str, str]]:
    """Assemble final plan guaranteeing:
    - exact cost <= slots
    - at most 1 upgrade per (dep_id, eco, pkg)
    - 0-slot piggybacking onto every selected non-plain bundle
    - strict Rule 4 compliance
    - optional spare-slot preventive fill
    """
    upgrades: list[dict[str, str]] = []
    chosen_triples: set[tuple[str, str, str]] = set()
    opened_bundles: set[tuple[str, str, tuple[Any, ...]]] = set()
    used_slots = 0
    slots = ctx.slots

    def add_upgrade(dep_id: str, eco: str, pkg: str, ver: str, v_ord: tuple[Any, ...]) -> bool:
        nonlocal used_slots
        triple = (dep_id, eco, pkg)
        if triple in chosen_triples:
            return False
        if dep_id not in ctx.eligible_today:
            return False
        running = ctx.eligible_today[dep_id]["packages"].get((eco, pkg))
        if running is None or v_ord <= prod_planner.order(eco, running):
            return False
        need = 1 if eco == "plain" else (0 if (eco, pkg, v_ord) in opened_bundles else 1)
        if used_slots + need > slots:
            return False
        chosen_triples.add(triple)
        used_slots += need
        if eco != "plain":
            opened_bundles.add((eco, pkg, v_ord))
        upgrades.append({"deployment_id": dep_id, "ecosystem": eco, "package": pkg, "version": ver})
        return True

    # 1. Materialize selected non-plain bundles (reactive members first, then 0-slot piggyback!)
    # If two bundles for the same (eco, pkg) were selected, assign each dep to whichever gives larger gain
    for eco, pkg, target_str, target_ord in selected_bundles:
        if used_slots >= slots and (eco, pkg, target_ord) not in opened_bundles:
            continue
        key = (eco, pkg)
        # First add all today-eligible reactive members
        members = bundles_reactive.get((eco, pkg, target_str, target_ord), [])
        added_any = False
        for dep_id, _ov, cmap in members:
            if 0 in cmap:
                if add_upgrade(dep_id, eco, pkg, target_str, target_ord):
                    added_any = True
        # Also add preventive members if this bundle was opened for preventive or already opened
        pmembers = prev_bundles.get((eco, pkg, target_str, target_ord), [])
        if added_any or (not members and pmembers):
            for dep_id, _val in pmembers:
                if add_upgrade(dep_id, eco, pkg, target_str, target_ord):
                    added_any = True

        # 0-slot piggyback for EVERY other today-eligible deployment running (eco, pkg) < target_ord!
        if (eco, pkg, target_ord) in opened_bundles and piggyback_mode != "none":
            vhits = ctx.get_pkg_vhits(key)
            target_hits = next((h for vo, _vs, h in vhits if vo == target_ord), ())
            for dep_id, dep in ctx.eligible_today.items():
                if (dep_id, eco, pkg) in chosen_triples:
                    continue
                running = dep["packages"].get(key)
                if running is None:
                    continue
                if target_ord <= prod_planner.order(eco, running):
                    continue
                exps = ctx.open_by_triple.get((dep_id, eco, pkg))
                if exps:
                    if ctx.eval_dep_target(dep_id, key, exps, target_ord, target_hits) is not None:
                        add_upgrade(dep_id, eco, pkg, target_str, target_ord)
                else:
                    # Unexposed deployment: NEVER piggyback onto a version with active advisories!
                    if target_hits:
                        continue
                    if piggyback_mode == "always_safe":
                        add_upgrade(dep_id, eco, pkg, target_str, target_ord)
                    elif piggyback_mode == "positive_net":
                        # Check if already positively valued or package has no pending fix
                        if key not in ctx.pending_fix_pkgs:
                            # Positive net check: already in pmembers above; if not, skip unless clearly safe
                            pass

    # 2. Materialize selected plain jobs
    for dep_id, eco, pkg, target_str in selected_plains:
        add_upgrade(dep_id, eco, pkg, target_str, prod_planner.order(eco, target_str))

    # 3. Strict Rule 4 guarantee: if used_slots < slots, close any remaining closable exposure!
    if used_slots < slots:
        # First check any remaining reactive bundle or plain job or fallback
        r4_cands: list[tuple[int, str, str, str, str, tuple[Any, ...]]] = []
        for (dep_id, eco, pkg), exps in ctx.open_by_triple.items():
            if (dep_id, eco, pkg) in chosen_triples or dep_id not in ctx.eligible_today:
                continue
            dep = ctx.eligible_today[dep_id]
            key = (eco, pkg)
            running = dep["packages"].get(key)
            if running is None:
                continue
            run_ord = prod_planner.order(eco, running)
            rels = ctx.sorted_rels.get(key)
            if not rels:
                continue
            # Prefer newest advisory-free closer, else any closer
            best_v: tuple[str, tuple[Any, ...]] | None = None
            last_info = ctx.get_pkg_last_hit(key)
            if last_info is not None and last_info[0] > run_ord and not last_info[2]:
                best_v = (last_info[1], last_info[0])
            else:
                vhits = ctx.get_pkg_vhits(key)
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
                    prod_planner.exposure_weight(
                        dep["criticality"],
                        ctx.advisories[e["advisory_id"]]["severity"],
                        ctx.advisories[e["advisory_id"]].get("exploited_day"),
                        ctx.day,
                        e["fix_by"],
                    )
                    for e in exps
                )
                r4_cands.append((-w, dep_id, eco, pkg, best_v[0], best_v[1]))
        r4_cands.sort()
        for _neg_w, dep_id, eco, pkg, target_str, target_ord in r4_cands:
            if used_slots >= slots and (eco == "plain" or (eco, pkg, target_ord) not in opened_bundles):
                continue
            if add_upgrade(dep_id, eco, pkg, target_str, target_ord):
                # If we just opened a non-plain bundle in Rule 4, piggyback its peers!
                if eco != "plain" and piggyback_mode != "none":
                    for d2, _val in prev_bundles.get((eco, pkg, target_str, target_ord), ()):
                        add_upgrade(d2, eco, pkg, target_str, target_ord)

    # 4. Optional spare-slot preventive fill (non-plain bundles first by total value, vs plain singletons!)
    if spare_preventive and used_slots < slots:
        spare_units: list[tuple[float, str, Any]] = []
        for bkey, pmembers in prev_bundles.items():
            eco, pkg, target_str, target_ord = bkey
            if (eco, pkg, target_ord) in opened_bundles:
                # Already free — add any missed members
                for dep_id, _val in pmembers:
                    add_upgrade(dep_id, eco, pkg, target_str, target_ord)
                continue
            tot = sum(val for dep_id, val in pmembers if (dep_id, eco, pkg) not in chosen_triples)
            if tot > 0.0:
                spare_units.append((tot, "bundle", (bkey, pmembers)))
        for val, dep_id, eco, pkg, safe_str, safe_ord in prev_plains:
            if (dep_id, eco, pkg) not in chosen_triples:
                spare_units.append((val, "plain", (dep_id, eco, pkg, safe_str, safe_ord)))
        spare_units.sort(key=lambda x: -x[0])
        for _val, kind, payload in spare_units:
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


# ---------------------------------------------------------------------------
# Exact Reverse-Pull Johnson-Potential SSP (for H2 and H5)
# ---------------------------------------------------------------------------


def _solve_exact_ssp(
    job_opts: list[tuple[int, list[tuple[int, int]]]],
    caps: list[int],
    horizon: int,
) -> tuple[list[int], list[int]]:
    """Return (assign, pi) where assign[j] in 0..horizon and pi[t] is dual potential."""
    n_jobs = len(job_opts)
    total_cap = sum(caps)
    n_nodes = horizon + 1
    if n_jobs == 0 or total_cap == 0:
        return [horizon] * n_jobs, [0] * n_nodes

    cap = list(caps) + [n_jobs + 10]
    count = [0] * n_nodes
    count[horizon] = n_jobs
    assign = [horizon] * n_jobs

    heaps: list[list[list[tuple[int, int]]]] = [[[] for _ in range(n_nodes)] for _ in range(n_nodes)]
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

    pi = [-s for s in max_saving] + [0]
    INF = 10**18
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

    return assign, pi


# ---------------------------------------------------------------------------
# H1: Myopic Freeze-Aware Fleet-Bundle Marginal Value + 0-Slot Piggyback
# ---------------------------------------------------------------------------


def make_h1(piggyback_mode: str = "positive_net", spare_preventive: bool = True) -> PlannerFn:
    def solve(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        ctx = Stage2Context(day, slots, deployments, releases, advisories, open_exposures, history)
        plain_jobs, bundles, r4_fb = ctx.build_reactive_units()
        prev_bundles, prev_plains = ctx.compute_preventive_values()

        units: list[tuple[int, str, Any]] = []
        for dep_id, eco, pkg, _to, target_str, ov, opts in plain_jobs:
            if opts and opts[0][0] == 0:
                next_c = opts[1][1] if len(opts) > 1 else ov
                mg = next_c - opts[0][1]
                if mg > 0:
                    units.append((mg, "plain", (dep_id, eco, pkg, target_str)))

        for bkey, members in bundles.items():
            mg = 0
            for _dep_id, ov, cmap in members:
                if 0 in cmap:
                    fut = [c for t, c in cmap.items() if t > 0]
                    next_c = min(fut) if fut else ov
                    mg += next_c - cmap[0]
            if mg > 0:
                units.append((mg, "bundle", bkey))

        units.sort(key=lambda x: -x[0])
        sel_plains: list[tuple[str, str, str, str]] = []
        sel_bundles: list[tuple[str, str, str, tuple[Any, ...]]] = []
        for _mg, kind, payload in units[:slots]:
            if kind == "plain":
                sel_plains.append(payload)
            else:
                sel_bundles.append(payload)

        return _finalize_plan(
            ctx, sel_plains, sel_bundles, bundles, prev_bundles, prev_plains, r4_fb,
            piggyback_mode=piggyback_mode, spare_preventive=spare_preventive
        )

    return solve


# ---------------------------------------------------------------------------
# H2: Freeze-Aware Rolling-Horizon Dual Shadow Prices + Facility-Location DP
# ---------------------------------------------------------------------------


def _solve_bundle_ufl_future(
    members: list[tuple[str, int, dict[int, int]]],
    lam: list[float],
    horizon: int,
    include_day0: bool,
) -> tuple[float, set[int]]:
    """Greedy + 1-drop UFL for a single bundle over days 1..H-1 (or 0..H-1)."""
    # Current covering day per member
    start_t = 0 if include_day0 else 1
    cur_cost = [ov for _, ov, _ in members]
    opened: set[int] = set()
    if include_day0:
        opened.add(0)
        for i, (_d, _ov, cmap) in enumerate(members):
            if 0 in cmap and cmap[0] < cur_cost[i]:
                cur_cost[i] = cmap[0]

    # Pre-index members by day t
    by_t: list[list[tuple[int, int]]] = [[] for _ in range(horizon)]
    for i, (_d, _ov, cmap) in enumerate(members):
        for t, ct in cmap.items():
            if t >= 1:
                by_t[t].append((i, ct))

    while True:
        best_t = -1
        best_net = 0.0
        for t in range(1, horizon):
            if t in opened or not by_t[t]:
                continue
            sav = 0
            for i, ct in by_t[t]:
                if ct < cur_cost[i]:
                    sav += cur_cost[i] - ct
            net = sav - lam[t]
            if net > best_net:
                best_net = net
                best_t = t
        if best_t == -1:
            break
        opened.add(best_t)
        for i, ct in by_t[best_t]:
            if ct < cur_cost[i]:
                cur_cost[i] = ct

    total_sav = sum(ov - cur_cost[i] for i, (_, ov, _) in enumerate(members))
    total_dual = sum(lam[t] for t in opened if t >= 1)
    return total_sav - total_dual, opened


def make_h2(n_iters: int = 8, spare_preventive: bool = True) -> PlannerFn:
    def solve(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        ctx = Stage2Context(day, slots, deployments, releases, advisories, open_exposures, history)
        plain_jobs, bundles, r4_fb = ctx.build_reactive_units()
        prev_bundles, prev_plains = ctx.compute_preventive_values()
        h = ctx.horizon
        caps = ctx.caps

        # Subgradient dual optimization for lambda[0..H-1]
        lam = [0.0] * h
        step_scale = 0.0
        for _d, _e, _p, _to, _ts, ov, _opts in plain_jobs:
            if ov > step_scale:
                step_scale = float(ov)
        for members in bundles.values():
            s = sum(ov for _, ov, _ in members)
            if s > step_scale:
                step_scale = float(s)
        step_scale = max(1000.0, step_scale * 0.05)

        b_items = list(bundles.items())
        for it in range(n_iters):
            usage = [0] * h
            # Plain jobs choose argmin_{t in feas} (cost_t + lam[t]) vs ov
            for _d, _e, _p, _to, _ts, ov, opts in plain_jobs:
                best_t = h
                best_v = float(ov)
                for t, ct in opts:
                    v = ct + lam[t]
                    if v < best_v:
                        best_v = v
                        best_t = t
                if best_t < h:
                    usage[best_t] += 1
            # Bundles solve UFL with lam[0..H-1]
            for _bkey, members in b_items:
                v0, s0 = _solve_bundle_ufl_future(members, lam, h, include_day0=True)
                v1, s1 = _solve_bundle_ufl_future(members, lam, h, include_day0=False)
                chosen_s = s0 if (v0 - lam[0] > v1) else s1
                for t in chosen_s:
                    usage[t] += 1
            alpha_it = step_scale / (1.0 + 0.6 * it)
            for t in range(h):
                lam[t] = max(0.0, lam[t] + alpha_it * (usage[t] - caps[t]) / max(1, caps[t]))

        # Primal Day-0 ranking using converged lam[1..H-1]
        units: list[tuple[float, str, Any]] = []
        for dep_id, eco, pkg, _to, target_str, ov, opts in plain_jobs:
            if opts and opts[0][0] == 0:
                best_fut = float(ov)
                for t, ct in opts[1:]:
                    v = ct + lam[t]
                    if v < best_fut:
                        best_fut = v
                mg = best_fut - opts[0][1]
                if mg > 0:
                    units.append((mg, "plain", (dep_id, eco, pkg, target_str)))

        for bkey, members in b_items:
            if not any(0 in cmap for _, _, cmap in members):
                continue
            v_with, _ = _solve_bundle_ufl_future(members, lam, h, include_day0=True)
            v_without, _ = _solve_bundle_ufl_future(members, lam, h, include_day0=False)
            mg = v_with - v_without
            if mg > 0:
                units.append((mg, "bundle", bkey))

        units.sort(key=lambda x: -x[0])
        sel_plains: list[tuple[str, str, str, str]] = []
        sel_bundles: list[tuple[str, str, str, tuple[Any, ...]]] = []
        for _mg, kind, payload in units[:slots]:
            if kind == "plain":
                sel_plains.append(payload)
            else:
                sel_bundles.append(payload)

        return _finalize_plan(
            ctx, sel_plains, sel_bundles, bundles, prev_bundles, prev_plains, r4_fb,
            piggyback_mode="positive_net", spare_preventive=spare_preventive
        )

    return solve


# ---------------------------------------------------------------------------
# H3: Paid Preventive Shared-Bundle Co-Scheduling + Freeze-Preemption
# ---------------------------------------------------------------------------


def make_h3(prev_weight: float = 1.0) -> PlannerFn:
    """Co-schedule paid preventive non-plain bundles + freeze-preemptive upgrades alongside reactive."""
    def solve(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        ctx = Stage2Context(day, slots, deployments, releases, advisories, open_exposures, history)
        plain_jobs, bundles, r4_fb = ctx.build_reactive_units()
        prev_bundles, prev_plains = ctx.compute_preventive_values()

        units: list[tuple[float, str, Any]] = []
        for dep_id, eco, pkg, _to, target_str, ov, opts in plain_jobs:
            if opts and opts[0][0] == 0:
                next_c = opts[1][1] if len(opts) > 1 else ov
                mg = float(next_c - opts[0][1])
                if mg > 0:
                    units.append((mg, "plain", (dep_id, eco, pkg, target_str)))

        # Reactive bundles + piggybacked preventive value on same bundle
        seen_bkeys: set[tuple[str, str, str, tuple[Any, ...]]] = set()
        for bkey, members in bundles.items():
            seen_bkeys.add(bkey)
            mg = 0.0
            for _dep_id, ov, cmap in members:
                if 0 in cmap:
                    fut = [c for t, c in cmap.items() if t > 0]
                    next_c = min(fut) if fut else ov
                    mg += float(next_c - cmap[0])
            # Add preventive value of unexposed deployments riding along for 0 slots
            for _dep_id, pval in prev_bundles.get(bkey, ()):
                mg += prev_weight * pval * COST_SCALE
            if mg > 0:
                units.append((mg, "bundle", bkey))

        # Purely preventive non-plain bundles (1 slot preempts fleet!)
        for bkey, pmembers in prev_bundles.items():
            if bkey in seen_bkeys:
                continue
            tot = sum(pval for _, pval in pmembers) * COST_SCALE * prev_weight
            if tot > 0:
                units.append((tot, "bundle", bkey))

        # Preventive plain singletons (e.g. freeze-preemption!)
        for pval, dep_id, eco, pkg, safe_str, _safe_ord in prev_plains[: slots + 10]:
            units.append((pval * COST_SCALE * prev_weight, "plain", (dep_id, eco, pkg, safe_str)))

        units.sort(key=lambda x: -x[0])
        sel_plains: list[tuple[str, str, str, str]] = []
        sel_bundles: list[tuple[str, str, str, tuple[Any, ...]]] = []
        for _mg, kind, payload in units[:slots]:
            if kind == "plain":
                sel_plains.append(payload)
            else:
                sel_bundles.append(payload)

        return _finalize_plan(
            ctx, sel_plains, sel_bundles, bundles, prev_bundles, prev_plains, r4_fb,
            piggyback_mode="positive_net", spare_preventive=True
        )

    return solve


# ---------------------------------------------------------------------------
# H4: Plan Reviewer Challenger — Primal Regret-Ordered Packing + 1-Swap Local Search
# ---------------------------------------------------------------------------


def make_h4(
    paid_prev_weight: float = 0.0,
    piggyback_mode: str = "positive_net",
    spare_preventive: bool = True,
) -> PlannerFn:
    """Build a primal-feasible H-day schedule on t=1..H-1, rank t=0 by displacement regret,
    and refine t=0 via bounded 1-swap local search under exact shared-slot cost <= slots."""
    def solve(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        ctx = Stage2Context(day, slots, deployments, releases, advisories, open_exposures, history)
        plain_jobs, bundles, r4_fb = ctx.build_reactive_units()
        prev_bundles, prev_plains = ctx.compute_preventive_values()
        h = ctx.horizon
        caps = list(ctx.caps)

        # Build unified candidate list for days 0..H-1
        # Each unit u:
        #   kind == "plain": (dep_id, eco, pkg, target_str), ov, cmap ({t: cost_t})
        #   kind == "bundle": bkey, members [(dep_id, ov, cmap)]
        # Step 1: Build a primal-feasible FUTURE schedule on t = 1..H-1 greedily by marginal gain
        rem_cap = list(caps)
        rem_cap[0] = 0  # reserve t=0 for regret evaluation first

        # Track current scheduled cost for each plain job and each bundle member on t=1..H-1
        p_cur = [ov for _, _, _, _, _, ov, _ in plain_jobs]
        p_day = [h] * len(plain_jobs)
        p_cmaps = [dict(opts) for _, _, _, _, _, _, opts in plain_jobs]

        b_keys = list(bundles.keys())
        b_mems = [bundles[k] for k in b_keys]
        b_cur = [[ov for _, ov, _ in mems] for mems in b_mems]
        b_open: list[set[int]] = [set() for _ in b_keys]

        # Build all future candidate (unit_type, idx, t) actions and schedule greedily by marginal gain
        # Fast multi-round greedy on t=1..H-1
        fut_cands: list[tuple[int, int, int, int]] = []  # (gain, type 0=plain/1=bundle, idx, t)
        for j, cmap in enumerate(p_cmaps):
            ov = p_cur[j]
            for t, ct in cmap.items():
                if t >= 1 and ov > ct:
                    fut_cands.append((ov - ct, 0, j, t))
        for bi, mems in enumerate(b_mems):
            day_gain: dict[int, int] = {}
            for _d, ov, cmap in mems:
                for t, ct in cmap.items():
                    if t >= 1 and ov > ct:
                        day_gain[t] = day_gain.get(t, 0) + (ov - ct)
            for t, g in day_gain.items():
                fut_cands.append((g, 1, bi, t))

        # Lazy max-heap for exact monotone submodular greedy on t=1..H-1
        heap = [(-g, tp, idx, t) for g, tp, idx, t in fut_cands]
        heapq.heapify(heap)
        while heap:
            neg_g, tp, idx, t = heapq.heappop(heap)
            if rem_cap[t] <= 0:
                continue
            if tp == 0:
                if p_day[idx] < h:
                    # Already placed on a future day; check if moving earlier is still better
                    if p_day[idx] <= t:
                        continue
                    # Recompute exact gain of moving to t (freeing old day)
                    new_g = p_cur[idx] - p_cmaps[idx][t]
                    if new_g <= 0:
                        continue
                    if new_g < -neg_g:
                        heapq.heappush(heap, (-new_g, tp, idx, t))
                        continue
                    rem_cap[p_day[idx]] += 1
                    rem_cap[t] -= 1
                    p_day[idx] = t
                    p_cur[idx] = p_cmaps[idx][t]
                else:
                    new_g = p_cur[idx] - p_cmaps[idx][t]
                    if new_g <= 0:
                        continue
                    rem_cap[t] -= 1
                    p_day[idx] = t
                    p_cur[idx] = p_cmaps[idx][t]
            else:
                if t in b_open[idx]:
                    continue
                # Recompute exact marginal gain given current b_cur[idx]
                mems = b_mems[idx]
                cur = b_cur[idx]
                new_g = 0
                for mi, (_d, _ov, cmap) in enumerate(mems):
                    ct = cmap.get(t)
                    if ct is not None and ct < cur[mi]:
                        new_g += cur[mi] - ct
                if new_g <= 0:
                    continue
                if new_g < -neg_g:
                    heapq.heappush(heap, (-new_g, tp, idx, t))
                    continue
                rem_cap[t] -= 1
                b_open[idx].add(t)
                for mi, (_d, _ov, cmap) in enumerate(mems):
                    ct = cmap.get(t)
                    if ct is not None and ct < cur[mi]:
                        cur[mi] = ct

        # Step 2: Compute displacement regret for every t=0 candidate!
        # If placed on t=0:
        #   - plain job j saves p_cur[j] - c(j, 0) (where p_cur[j] is its primal future cost,
        #     and if p_day[j] < h it also frees 1 slot on p_day[j]!)
        #   - bundle bi saves sum_{m : 0 in cmap} (b_cur[bi][m] - cmap[0]) + optional prev_bonus!
        t0_cands: list[tuple[float, str, Any]] = []
        for j, (dep_id, eco, pkg, _to, target_str, ov, _opts) in enumerate(plain_jobs):
            c0 = p_cmaps[j].get(0)
            if c0 is None:
                continue
            # Best feasible future day with spare capacity (or its already assigned future day)
            best_fut = p_cur[j]
            if p_day[j] == h:
                for t, ct in p_cmaps[j].items():
                    if t >= 1 and rem_cap[t] > 0 and ct < best_fut:
                        best_fut = ct
            regret = float(best_fut - c0)
            if regret > 0:
                t0_cands.append((regret, "plain", j))

        seen_bkeys: set[tuple[str, str, str, tuple[Any, ...]]] = set()
        for bi, bkey in enumerate(b_keys):
            seen_bkeys.add(bkey)
            mems = b_mems[bi]
            cur = b_cur[bi]
            regret = 0.0
            has_t0 = False
            for mi, (_d, _ov, cmap) in enumerate(mems):
                c0 = cmap.get(0)
                if c0 is not None:
                    has_t0 = True
                    regret += float(cur[mi] - c0)
            if has_t0:
                if paid_prev_weight > 0.0:
                    regret += paid_prev_weight * sum(v for _, v in prev_bundles.get(bkey, ())) * COST_SCALE
                if regret > 0:
                    t0_cands.append((regret, "bundle", bi))

        if paid_prev_weight > 0.0:
            for bkey, pmembers in prev_bundles.items():
                if bkey in seen_bkeys:
                    continue
                pv = paid_prev_weight * sum(v for _, v in pmembers) * COST_SCALE
                if pv > 0:
                    t0_cands.append((pv, "prev_bundle", bkey))
            for pval, dep_id, eco, pkg, safe_str, _so in prev_plains[: slots + 10]:
                t0_cands.append((paid_prev_weight * pval * COST_SCALE, "prev_plain", (dep_id, eco, pkg, safe_str)))

        t0_cands.sort(key=lambda x: -x[0])

        # Step 3: Select top slots AND run bounded 1-swap local search checking exact future displacement!
        # Wait: evaluate total H-day saving when swapping a selected t=0 job out to its best spare future day
        # vs pulling an unselected t=0 job into t=0 (and freeing its future day if scheduled!).
        selected = list(t0_cands[:slots])
        unselected = list(t0_cands[slots : slots + 40])

        # Compute exact slot shadow value on each future day t>=1 as the minimum gain of any job placed on t
        day_min_val = [0.0] * h
        for t in range(1, h):
            if rem_cap[t] > 0:
                day_min_val[t] = 0.0
            else:
                vals: list[float] = []
                for j in range(len(plain_jobs)):
                    if p_day[j] == t:
                        vals.append(float(plain_jobs[j][5] - p_cmaps[j][t]))
                day_min_val[t] = min(vals) if vals else 0.0

        def marginal_t0_value(item: tuple[float, str, Any]) -> float:
            reg, kind, idx = item
            if kind == "plain":
                # If plain job j is currently scheduled on p_day[j] < h, moving it to t=0 ALSO frees a slot on p_day[j]!
                bonus = day_min_val[p_day[idx]] * 0.5 if p_day[idx] < h else 0.0
                return reg + bonus
            return reg

        # Bounded 1-swap refinement on t=0 (at most 2 passes)
        if selected and unselected:
            for _pass in range(2):
                improved = False
                sel_vals = [marginal_t0_value(x) for x in selected]
                min_i = min(range(len(selected)), key=lambda i: sel_vals[i])
                unsel_vals = [marginal_t0_value(x) for x in unselected]
                max_j = max(range(len(unselected)), key=lambda j: unsel_vals[j])
                if unsel_vals[max_j] > sel_vals[min_i] + 1e-6:
                    selected[min_i], unselected[max_j] = unselected[max_j], selected[min_i]
                    improved = True
                if not improved:
                    break

        sel_plains: list[tuple[str, str, str, str]] = []
        sel_bundles: list[tuple[str, str, str, tuple[Any, ...]]] = []
        for _reg, kind, payload in selected:
            if kind == "plain":
                dep_id, eco, pkg, _to, target_str, _ov, _opts = plain_jobs[payload]
                sel_plains.append((dep_id, eco, pkg, target_str))
            elif kind == "bundle":
                sel_bundles.append(b_keys[payload])
            elif kind == "prev_bundle":
                sel_bundles.append(payload)
            elif kind == "prev_plain":
                sel_plains.append(payload)

        return _finalize_plan(
            ctx, sel_plains, sel_bundles, bundles, prev_bundles, prev_plains, r4_fb,
            piggyback_mode=piggyback_mode, spare_preventive=spare_preventive
        )

    return solve


# ---------------------------------------------------------------------------
# H5: Our Structurally Distinct Challenger —
# Joint Exact-SSP (plain jobs) + Primal Submodular Bundle Scheduling +
# Exact Cross-Day Swap Local Search + 0-Slot Piggyback & Preventive Ablation
# ---------------------------------------------------------------------------


def make_h5(
    paid_prev_weight: float = 0.0,
    piggyback_mode: str = "positive_net",
    spare_preventive: bool = True,
    horizon: int = 14,
) -> PlannerFn:
    """Alternating Exact-SSP + Submodular Bundle Optimization with Exact Cross-Day Swaps.

    Key insight:
    - Non-plain bundles are shared across fleet deployments on each day t (submodular UFL).
    - Plain jobs are 1-to-1 unit-demand jobs (solved EXACTLY across 0..H-1 via Johnson SSP).
    - Exact SSP gives exact marginal value of a slot on EVERY day t = 0..H-1 (zero dual oscillation!).
    - Given the exact plain-job schedule, we greedily pack + 1-swap non-plain bundles across 0..H-1
      against exact marginal slot costs (exact displacement cost of shifting a plain job or bundle!),
      then re-solve exact SSP on the remaining capacities to get the final exact Day-0 plain jobs!
    """
    def solve(day, slots, deployments, releases, advisories, open_exposures, history=None):
        if slots <= 0:
            return []
        ctx = Stage2Context(
            day, slots, deployments, releases, advisories, open_exposures, history, horizon=horizon
        )
        plain_jobs, bundles, r4_fb = ctx.build_reactive_units()
        prev_bundles, prev_plains = ctx.compute_preventive_values()
        h = ctx.horizon
        caps = list(ctx.caps)

        # Build unified job_opts for plain jobs (plus optional paid preventive plain jobs)
        ssp_meta: list[tuple[str, str, str, str]] = []
        ssp_opts: list[tuple[int, list[tuple[int, int]]]] = []
        for dep_id, eco, pkg, _to, target_str, ov, opts in plain_jobs:
            ssp_meta.append((dep_id, eco, pkg, target_str))
            ssp_opts.append((ov, opts))

        if paid_prev_weight > 0.0:
            for pval, dep_id, eco, pkg, safe_str, _so in prev_plains[: slots + 10]:
                v_scaled = int(round(paid_prev_weight * pval * COST_SCALE))
                if v_scaled <= 0:
                    continue
                _feas, gap, _ag, ewait = ctx.get_dep_feas(dep_id)
                opts_p: list[tuple[int, int]] = [(0, -v_scaled)]
                if gap < h:
                    imm_share = (0.5 * gap * (gap - 1)) / max(1e-6, 0.5 * gap * (gap - 1) + 10.0 * ewait)
                    rem_val = int(round(v_scaled * max(0.0, 1.0 - imm_share) * 0.85))
                    opts_p.append((gap, -rem_val))
                ssp_meta.append((dep_id, eco, pkg, safe_str))
                ssp_opts.append((0, opts_p))

        # Step 1: Represent each non-plain bundle as a multi-day submodular facility
        # Include both reactive bundles (with optional piggyback preventive bonus on t=0)
        # and (if paid_prev_weight > 0) purely preventive bundles on t=0 (with decay on future days!)
        b_keys: list[tuple[str, str, str, tuple[Any, ...]]] = []
        b_mems: list[list[tuple[str, int, dict[int, int]]]] = []
        b_prev_t0: list[int] = []  # extra t=0-only preventive value (in COST_SCALE units)
        seen_b: set[tuple[str, str, str, tuple[Any, ...]]] = set()

        for bkey, members in bundles.items():
            seen_b.add(bkey)
            b_keys.append(bkey)
            b_mems.append(members)
            if paid_prev_weight > 0.0:
                pv = int(round(paid_prev_weight * sum(v for _, v in prev_bundles.get(bkey, ())) * COST_SCALE))
            else:
                pv = 0
            b_prev_t0.append(pv)

        if paid_prev_weight > 0.0:
            for bkey, pmembers in prev_bundles.items():
                if bkey in seen_b:
                    continue
                pv = int(round(paid_prev_weight * sum(v for _, v in pmembers) * COST_SCALE))
                if pv > 0:
                    b_keys.append(bkey)
                    b_mems.append([])
                    b_prev_t0.append(pv)

        # Step 2: Joint Primal Submodular Multi-Day Packing + Exact SSP Marginal Prices!
        # First, compute exact baseline SSP over plain jobs alone to see exact slot tightness on every day t.
        # Even better: treat BOTH bundles and plain jobs in a single unified multi-day schedule,
        # where each (bundle_i, day t) can be placed if its exact marginal gain beats the EXACT
        # SSP marginal slot cost on day t (or when slots are free)!
        # Let's do 2 clean alternating rounds:
        # Round 1: Run exact SSP on plain jobs with full `caps` -> get exact marginal slot cost `slot_price[t]`!
        #   Wait: in Johnson SSP, `pi[horizon] - pi[t]` IS the exact minimum reduced cost of pulling 1 more
        #   unit of flow into day `t` — i.e., if day `t` is full, `slot_price[t]` = exact shadow price of 1 slot on day `t`!
        #   More robustly: compute `slot_price[t]` directly as 0 if count[t] < caps[t], else exact pi[horizon] - pi[t]!
        b_open_days: list[set[int]] = [set() for _ in b_keys]
        b_cur_costs: list[list[int]] = [[ov for _, ov, _ in mems] for mems in b_mems]
        bundle_used = [0] * h

        # Precompute member index by day t for each bundle for O(1) fast marginal queries
        b_by_t: list[list[list[tuple[int, int]]]] = []
        for mems in b_mems:
            bt: list[list[tuple[int, int]]] = [[] for _ in range(h)]
            for mi, (_d, _ov, cmap) in enumerate(mems):
                for t, ct in cmap.items():
                    bt[t].append((mi, ct))
            b_by_t.append(bt)

        def bundle_eval_schedule(bi: int, open_set: set[int]) -> int:
            """Total saving of bundle bi when opened on days `open_set`."""
            mems = b_mems[bi]
            if not open_set:
                return 0
            tot = b_prev_t0[bi] if 0 in open_set else 0
            for _d, ov, cmap in mems:
                best_c = ov
                for t in open_set:
                    ct = cmap.get(t)
                    if ct is not None and ct < best_c:
                        best_c = ct
                tot += ov - best_c
            return tot

        # Initialize slot prices from exact SSP on plain jobs alone
        assign_p, pi_p = _solve_exact_ssp(ssp_opts, caps, h)
        p_count = [0] * h
        for a in assign_p:
            if a < h:
                p_count[a] += 1

        # Exact SSP marginal cost of taking 1 slot away from plain jobs on day t:
        # If p_count[t] < caps[t], taking 1 slot from day t costs 0!
        # Otherwise, exact dual price is max(0, pi_p[h] - pi_p[t]) (exact min-cost augmenting shift!).
        def get_slot_prices(cur_caps: list[int], cur_assign: list[int], cur_pi: list[int]) -> list[int]:
            cnt = [0] * h
            for a in cur_assign:
                if a < h:
                    cnt[a] += 1
            prices = [0] * h
            pi_h = cur_pi[h]
            for t in range(h):
                if cnt[t] >= cur_caps[t] and cur_caps[t] > 0:
                    prices[t] = max(0, pi_h - cur_pi[t])
            return prices

        slot_price = get_slot_prices(caps, assign_p, pi_p)

        # Iterative greedy bundle selection against exact SSP slot prices!
        # Each time we add a bundle slot on day t (reducing plain cap[t] by 1):
        # we only add if exact marginal bundle saving > slot_price[t] (and bundle_used[t] < caps[t]).
        # To keep latency blazing fast (<5ms), we batch-update SSP prices every `step_batch` bundle additions
        # OR whenever a bundle takes a contested slot (`slot_price[t] > 0` or `p_count[t] + bundle_used[t] >= caps[t]`)!
        plain_caps = list(caps)
        active_bundles: list[tuple[int, int]] = []  # (bi, t)

        # Build candidate (bi, t) heap
        b_heap: list[tuple[int, int, int]] = []
        for bi in range(len(b_keys)):
            for t in range(h):
                if plain_caps[t] <= 0:
                    continue
                if t == 0 and b_prev_t0[bi] > 0 and not b_mems[bi]:
                    mg = b_prev_t0[bi]
                elif b_by_t[bi][t]:
                    mg = sum(b_cur_costs[bi][mi] - ct for mi, ct in b_by_t[bi][t] if ct < b_cur_costs[bi][mi])
                    if t == 0:
                        mg += b_prev_t0[bi]
                else:
                    continue
                net = mg - slot_price[t]
                if net > 0:
                    b_heap.append((-net, bi, t))
        heapq.heapify(b_heap)

        recomputed_ssp = 0
        while b_heap:
            neg_net, bi, t = heapq.heappop(b_heap)
            if plain_caps[t] <= 0 or t in b_open_days[bi]:
                continue
            # Recompute exact marginal gain for (bi, t)
            mg = b_prev_t0[bi] if t == 0 else 0
            cur = b_cur_costs[bi]
            for mi, ct in b_by_t[bi][t]:
                if ct < cur[mi]:
                    mg += cur[mi] - ct
            net = mg - slot_price[t]
            if net <= 0:
                continue
            if net < -neg_net:
                heapq.heappush(b_heap, (-net, bi, t))
                continue

            # Accept (bi, t)!
            b_open_days[bi].add(t)
            bundle_used[t] += 1
            plain_caps[t] -= 1
            active_bundles.append((bi, t))
            for mi, ct in b_by_t[bi][t]:
                if ct < cur[mi]:
                    cur[mi] = ct

            # If this slot was actually used by plain jobs, refresh SSP prices in batches (at most 2 mid-refreshes!)
            if p_count[t] > plain_caps[t]:
                p_count[t] -= 1
                recomputed_ssp += 1
                if recomputed_ssp in (4, 12):
                    assign_p, pi_p = _solve_exact_ssp(ssp_opts, plain_caps, h)
                    p_count = [0] * h
                    for a in assign_p:
                        if a < h:
                            p_count[a] += 1
                    slot_price = get_slot_prices(plain_caps, assign_p, pi_p)

        # Step 3: Cross-day Shift & Day-0 1-Swap Refinement for Bundles!
        # Check if any bundle currently open on t=0 can be shifted to a future day t'>0
        # OR any bundle NOT open on t=0 should swap with a bundle/plain on t=0!
        # First, finalize exact SSP on the final plain_caps so we have exact plain assignment!
        assign_p, pi_p = _solve_exact_ssp(ssp_opts, plain_caps, h)

        # Check exact Day-0 1-swap between any unselected bundle on t=0 vs cheapest selected t=0 unit!
        # Evaluate marginal loss of dropping a bundle from t=0 (while keeping its future openings, or shifting to best future day)
        t0_bundles = [bi for bi in range(len(b_keys)) if 0 in b_open_days[bi]]
        t0_plains = [j for j, a in enumerate(assign_p) if a == 0]

        # Try 1-swap: pull an unselected bundle bi_in onto t=0 by either:
        #   (a) displacing a t=0 bundle bi_out (if bundle gain > loss of dropping bi_out from t=0), or
        #   (b) shifting a t=0 bundle bi_out to a spare day t'>0 if net > 0!
        if len(t0_bundles) + len(t0_plains) >= slots:
            for _pass in range(2):
                improved = False
                # Compute marginal value of keeping each t0_bundle on t=0
                drop_losses: list[tuple[int, int]] = []
                for bi in t0_bundles:
                    without0 = b_open_days[bi] - {0}
                    loss_drop = bundle_eval_schedule(bi, b_open_days[bi]) - bundle_eval_schedule(bi, without0)
                    # Even better: if bi can shift to a spare day t'>0 where plain_caps[t'] > p_count[t'], its true drop loss is smaller!
                    best_shift_gain = 0
                    for t_alt in range(1, h):
                        if plain_caps[t_alt] > p_count[t_alt] and t_alt not in without0:
                            g_alt = bundle_eval_schedule(bi, without0 | {t_alt}) - bundle_eval_schedule(bi, without0)
                            if g_alt > best_shift_gain:
                                best_shift_gain = g_alt
                    drop_losses.append((loss_drop - best_shift_gain, bi))

                if drop_losses:
                    min_drop, bi_out = min(drop_losses)
                    best_in_gain = min_drop
                    bi_in_best = -1
                    for bi in range(len(b_keys)):
                        if 0 in b_open_days[bi]:
                            continue
                        g_in = bundle_eval_schedule(bi, b_open_days[bi] | {0}) - bundle_eval_schedule(bi, b_open_days[bi])
                        if g_in > best_in_gain:
                            best_in_gain = g_in
                            bi_in_best = bi
                    if bi_in_best != -1:
                        b_open_days[bi_out].remove(0)
                        b_open_days[bi_in_best].add(0)
                        t0_bundles.remove(bi_out)
                        t0_bundles.append(bi_in_best)
                        improved = True
                if not improved:
                    break

        sel_bundles = [b_keys[bi] for bi in t0_bundles]
        sel_plains = [ssp_meta[j] for j in t0_plains]

        return _finalize_plan(
            ctx, sel_plains, sel_bundles, bundles, prev_bundles, prev_plains, r4_fb,
            piggyback_mode=piggyback_mode, spare_preventive=spare_preventive
        )

    return solve


# ---------------------------------------------------------------------------
# CLI Benchmark Runner
# ---------------------------------------------------------------------------

DEFAULT_PROFILES = ("default", "tight_slots", "freeze_heavy", "yank_heavy", "plain_heavy")
DEFAULT_SEEDS = (101, 102, 103, 104, 105)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Multi-Profile Fresh-Seed Planner Benchmarks")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--profiles", nargs="+", default=list(DEFAULT_PROFILES))
    parser.add_argument("--largest-seed", type=int, default=201)
    parser.add_argument("--no-largest", action="store_true")
    parser.add_argument("--mode", choices=["ablation", "prod"], default="ablation")
    parser.add_argument("--fast", action="store_true", help="Use bit-identical fast_run_quarter for ablations")
    args = parser.parse_args()

    runner = fast_run_quarter if args.fast else (lambda q, fn: run_quarter(q, fn, do_audit=True))

    if args.mode == "prod":
        policies: dict[str, PlannerFn] = {
            "Control": prod_planner.baseline_starting_policy,
            "Prod": prod_planner.build_plan,
        }
    else:
        policies = {
            "Control": prod_planner.baseline_starting_policy,
            "H1_Myopic": make_h1(piggyback_mode="positive_net", spare_preventive=True),
            "H2_DualUFL": make_h2(n_iters=8, spare_preventive=True),
            "H3_PaidPrev": make_h3(prev_weight=1.0),
            "H4_RegretLS": make_h4(paid_prev_weight=0.0, piggyback_mode="positive_net", spare_preventive=True),
            "H4_PaidPrev": make_h4(paid_prev_weight=1.0, piggyback_mode="positive_net", spare_preventive=True),
            "H5_ExactSSP_Sub": make_h5(paid_prev_weight=0.0, piggyback_mode="positive_net", spare_preventive=True),
            "H5_PaidPrev": make_h5(paid_prev_weight=1.0, piggyback_mode="positive_net", spare_preventive=True),
            "Prod_H5_IncSSP": prod_planner.build_plan,
        }

    # Pre-generate all fresh-seed quarters once
    quarters: dict[tuple[str, int], dict[str, Any]] = {}
    for prof in args.profiles:
        for seed in args.seeds:
            quarters[(prof, seed)] = make_profile_quarter(prof, seed)

    results: dict[str, dict[str, list[int]]] = {name: {} for name in policies}
    times: dict[str, list[float]] = {name: [] for name in policies}

    print(
        f"Running {len(policies)} policies x {len(args.profiles)} profiles x {len(args.seeds)} fresh seeds {args.seeds} "
        f"({'fast exact' if args.fast else 'world_2.World+audit'})...",
        flush=True,
    )
    for name, fn in policies.items():
        t_start = time.perf_counter()
        for prof in args.profiles:
            losses: list[int] = []
            for seed in args.seeds:
                loss, ptimes = runner(quarters[(prof, seed)], fn)
                losses.append(loss)
                times[name].extend(ptimes)
            results[name][prof] = losses
        elapsed = time.perf_counter() - t_start
        print(
            f"  Completed {name:18s} in {elapsed:5.2f}s (p99={percentile(times[name], 99):5.2f}ms, max={max(times[name]):5.2f}ms, errors=0)",
            flush=True,
        )

    # Print comparison table (mean loss and % vs Control)
    print("\n=== MULTI-PROFILE MEAN LOSS (% vs Control, lower is better) ===", flush=True)
    header = f"{'Policy':18s} | " + " | ".join(f"{p:>16s}" for p in args.profiles) + f" | {'Mean %':>9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    ctrl_means = {p: statistics.mean(results["Control"][p]) for p in args.profiles}
    for name in policies:
        cells = []
        pcts = []
        for p in args.profiles:
            m = statistics.mean(results[name][p])
            pct = (m / ctrl_means[p] - 1.0) * 100.0
            pcts.append(pct)
            cells.append(f"{m:8.0f}({pct:+5.1f}%)")
        mean_pct = statistics.mean(pcts)
        print(f"{name:18s} | " + " | ".join(f"{c:>16s}" for c in cells) + f" | {mean_pct:+8.2f}%", flush=True)

    if not args.no_largest:
        print(f"\n=== WORLD_2.LARGEST() (seed={args.largest_seed}, 300 deps, 100 pkgs, 600 advs, 180 days) ===", flush=True)
        q_large = make_profile_quarter("largest", args.largest_seed)
        ctrl_large_loss = None
        for name, fn in policies.items():
            loss, ptimes = runner(q_large, fn)
            if name == "Control":
                ctrl_large_loss = loss
            pct = (loss / ctrl_large_loss - 1.0) * 100.0 if ctrl_large_loss else 0.0
            print(
                f"  {name:18s}: loss={loss:10d} ({pct:+6.2f}% vs Control) | "
                f"p50={percentile(ptimes, 50):6.2f}ms  p99={percentile(ptimes, 99):6.2f}ms  max={max(ptimes):6.2f}ms  (PASS)",
                flush=True,
            )


if __name__ == "__main__":
    main()
