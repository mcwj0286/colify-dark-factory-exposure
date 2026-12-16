"""Reproducible multi-profile, fresh-seed benchmark & ablation harness for Stage 4 Exposure planner.

Benchmarks strictly on fresh synthetic seeds across ALL 4 official `world_4.PROFILES`:
  1. standard    : Stage 4 revisions, late exploits, late scans, acceptances, 10% upgrade failures
  2. shared      : 5 bundle waves with shared cohort windows + all Stage 4 dynamics
  3. staggered   : 5 bundle waves with staggered maintenance windows + all Stage 4 dynamics
  4. interrupted : shared bundle waves + 4-day multi-team synchronous upgrade outages
PLUS `world_4.largest(profile)` (300 deps, 20 teams, ~85-100 pkgs, ~595-600 advs, 180 days)
loss & p99 latency verification.

Compares:
  - C0: Exact Stage 4 "A starting policy" (Control baseline)
  - H1: Stage 3 Solver + Stage 4 Acceptance/Withdrawal/Newest-Target Baseline
  - H2: H1 + Sticky Team Outage HMM & Single-Attempt Late-Scan Discounting
  - H3: H2 + Exact Late-Exploit (truth=True) Posterior + Amendment SLA-Cliff + Retry Amplification
  - H4: Joint Multi-Day Stochastic Cohort & Retry Allocation
  - H5: Plan Reviewer Challenger — Semi-Markov Run-Length Outage + Cross-Team Sync + VoI Probe
        + Exact Deployment-Level Multi-Attempt Late-Scan Bayes + Full Stage 4 Objective
  - H6: Joint Semi-Markov Future-Projected Continuation Hypergraph + Exact Deployment-Level
        Multi-Attempt Late-Scan Bayes + VoI Probing + Outage-Aware Preventive & Rule-4 Ranking

Every single trial runs through the official `world_4.World` simulator and `world_4.audit`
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
import world_4  # type: ignore  # noqa: E402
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
# Exact In-Memory Stage 4 Service compatible with world_4.World & world_4.audit
# ---------------------------------------------------------------------------


class LocalService4:
    """Exact in-memory Stage 4 service passing world_4.World + world_4.audit."""

    def __init__(self, planner_fn: PlannerFn):
        self.planner_fn = planner_fn
        self.plan_times_ms: list[float] = []
        self.reset_state()

    def reset_state(self) -> None:
        self.deployments: dict[str, dict[str, Any]] = {}
        self.settings: dict[str, list[tuple[int, int, list[int]]]] = {}
        self.all_releases: dict[tuple[str, str], list[tuple[tuple[Any, ...], str]]] = {}
        self.release_requires: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self.req_by_ord: dict[tuple[str, str, tuple[Any, ...]], list[tuple[str, dict[str, Any]]]] = {}
        self.yanked_ords: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
        self.yanked_strings: dict[tuple[str, str], list[str]] = {}
        self.active_releases: dict[tuple[str, str], list[str]] = {}

        self.advisories: dict[str, dict[str, Any]] = {}
        self.adv_by_pkg: dict[tuple[str, str], list[str]] = {}
        self.revisions: dict[str, list[tuple[int, int, list[dict[str, Any]], int]]] = {}
        self.gone: dict[str, tuple[int, int]] = {}

        self.scans: dict[str, list[tuple[int, int, dict[tuple[str, str], str]]]] = {}
        self.dep_scan_days: dict[str, list[int]] = {}
        self.ran: dict[str, set[tuple[str, str]]] = {}
        self.live: dict[str, dict[str, Any]] = {}

        self.acceptances: dict[tuple[str, str], list[tuple[int, int]]] = {}
        self.past_plan_slots: list[tuple[int, int]] = []
        self.past_plans: list[dict[str, Any]] = []

        self.accepted_day: int = 0
        self.seq: int = 0
        self.knew_rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self.knew_summary: dict[tuple[int, int], dict[str, Any]] = {}
        self._rows_cache: dict[int, list[dict[str, Any]]] = {}
        self._rows_keys_cache: dict[int, list[tuple[str, str]]] = {}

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
            self.settings[dep_id] = [(0, dep["criticality"], list(dep["windows"]))]
            self.dep_scan_days[dep_id] = []

    def _rebuild_active(self, key: tuple[str, str]) -> None:
        yords = self.yanked_ords.get(key, set())
        self.active_releases[key] = [
            v_str for v_ord, v_str in self.all_releases.get(key, ()) if v_ord not in yords
        ]

    def _needs_fn(self, key_str: str, ver: str) -> list[tuple[str, dict[str, Any]]]:
        eco, pkg = key_str.split("/")
        return self.req_by_ord.get((eco, pkg, world_2.order(eco, ver)), [])

    def _covering(self, adv_id: str, at: tuple[int, int]) -> tuple[list[dict[str, Any]], int] | None:
        g = self.gone.get(adv_id)
        if g is not None and g <= at:
            return None
        revs = self.revisions.get(adv_id, ())
        found = None
        for r in revs:
            if (r[0], r[1]) <= at:
                found = (r[2], r[3])
            else:
                break
        return found

    def _severity_on(self, adv_id: str, day: int) -> int:
        revs = self.revisions[adv_id]
        sev = revs[0][3]
        for r in revs:
            if r[0] <= day:
                sev = r[3]
            else:
                break
        return sev

    def _until(self, dep_id: str, adv_id: str, day: int) -> int | None:
        best: int | None = None
        for f_d, u_d in self.acceptances.get((dep_id, adv_id), ()):
            if f_d <= day <= u_d:
                if best is None or u_d > best:
                    best = u_d
        return best

    def _moment(
        self,
        dep_id: str,
        day: int,
        seq: int,
        running: dict[tuple[str, str], str] | None = None,
        adv_id: str | None = None,
    ) -> None:
        live = self.live.setdefault(dep_id, {"running": {}, "held": {}, "made": [], "via": {}})
        if running is not None:
            live["running"] = running
            str_run = {f"{eco}/{pkg}": v for (eco, pkg), v in running.items()}
            live["via"] = world_3.tops(str_run, self._needs_fn)
            check: set[str] = set(live["held"])
            for key in running:
                for aid in self.adv_by_pkg.get(key, ()):
                    check.add(aid)
        else:
            check = {adv_id} if adv_id is not None else set()

        for changed in sorted(check):
            adv = self.advisories[changed]
            key = (adv["ecosystem"], adv["package"])
            v = live["running"].get(key)
            then = self._covering(changed, (day, seq))
            record = live["held"].get(changed)
            if v is None or then is None or not world_2.inside(key[0], v, then[0]):
                if record is not None:
                    record["closed"] = day
                    del live["held"][changed]
                continue
            if record is None:
                record = {
                    "advisory_id": changed,
                    "key": key,
                    "opened_day": day,
                    "fix_by": world_2.fix_by(day, then[1]),
                    "closed": None,
                    "changes": [],
                }
                live["held"][changed] = record
                live["made"].append(record)
            k_str = f"{key[0]}/{key[1]}"
            change = [day, v, live["via"].get(k_str, [])]
            if record["changes"] and record["changes"][-1][0] == day:
                record["changes"].pop()
            if not record["changes"] or record["changes"][-1][1:] != change[1:]:
                record["changes"].append(change)

    def _rebuild_dep(self, dep_id: str) -> None:
        self.live.pop(dep_id, None)
        moments: list[tuple[int, int, dict[tuple[str, str], str] | None, str | None]] = [
            (d, s, run, None) for d, s, run in self.scans.get(dep_id, ())
        ]
        for key in self.ran.get(dep_id, ()):
            for aid in self.adv_by_pkg.get(key, ()):
                for r_d, r_s, _, _ in self.revisions[aid]:
                    moments.append((r_d, r_s, None, aid))
                if aid in self.gone:
                    g_d, g_s = self.gone[aid]
                    moments.append((g_d, g_s, None, aid))
        moments.sort(key=lambda m: (m[0], m[1]))
        for d, s, run, aid in moments:
            if run is not None or dep_id in self.live:
                self._moment(dep_id, d, s, run, aid)

    def _retell_adv(self, adv_id: str, at: tuple[int, int]) -> None:
        adv = self.advisories[adv_id]
        key = (adv["ecosystem"], adv["package"])
        for dep_id, live in self.live.items():
            if key in live["running"]:
                self._moment(dep_id, at[0], at[1], adv_id=adv_id)

    def _rows_at(self, day: int) -> list[dict[str, Any]]:
        cached = self._rows_cache.get(day)
        if cached is not None:
            return cached
        rows: list[dict[str, Any]] = []
        for dep_id in sorted(self.deployments):
            made = self.live.get(dep_id, {}).get("made", ())
            for record in made:
                if record["opened_day"] <= day and (record["closed"] is None or record["closed"] > day):
                    v = ""
                    via: list[str] = []
                    for c_d, c_v, c_via in record["changes"]:
                        if c_d <= day:
                            v = c_v
                            via = c_via
                        else:
                            break
                    aid = record["advisory_id"]
                    adv = self.advisories[aid]
                    until = self._until(dep_id, aid, day)
                    due = world_2.fix_by(record["opened_day"], self._severity_on(aid, day))
                    eco, pkg = record["key"]
                    rows.append(
                        {
                            "deployment_id": dep_id,
                            "advisory_id": aid,
                            "ecosystem": eco,
                            "package": pkg,
                            "version": v,
                            "opened_day": record["opened_day"],
                            "fix_by": due,
                            "exploited": adv["exploited_day"] is not None and adv["exploited_day"] <= day,
                            "overdue": day > due and until is None,
                            "via": list(via),
                            "accepted_until": until,
                        }
                    )
        rows.sort(key=lambda r: (r["deployment_id"], r["advisory_id"]))
        self._rows_cache[day] = rows
        self._rows_keys_cache[day] = [(r["deployment_id"], r["advisory_id"]) for r in rows]
        return rows

    def _criticality_on(self, dep_id: str, day: int) -> int:
        c = self.settings[dep_id][0][1]
        for s_d, s_c, _ in self.settings[dep_id]:
            if s_d <= day:
                c = s_c
            else:
                break
        return c

    def _compute_summary(self, as_of_day: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
        risk = 0
        overdue = 0
        exploited_open = 0
        for r in rows:
            if r["overdue"]:
                overdue += 1
            if r["exploited"]:
                exploited_open += 1
            if r["accepted_until"] is None:
                crit = self._criticality_on(r["deployment_id"], as_of_day)
                sev = self._severity_on(r["advisory_id"], as_of_day)
                risk += world_2.weight(
                    crit,
                    sev,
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

    def _dep_at(self, dep_id: str, day: int) -> dict[str, Any]:
        dep = self.deployments[dep_id]
        crit, wins = self.settings[dep_id][0][1], self.settings[dep_id][0][2]
        for s_d, s_c, s_w in self.settings[dep_id]:
            if s_d <= day:
                crit, wins = s_c, s_w
            else:
                break
        scans = [s for s in self.scans.get(dep_id, ()) if s[0] <= day]
        if scans:
            running = max(scans, key=lambda s: (s[0], s[1]))[2]
            last_scan = max(s[0] for s in scans)
        else:
            running = {}
            last_scan = None
        return {
            "deployment_id": dep_id,
            "team_id": dep["team_id"],
            "criticality": crit,
            "windows": list(wins),
            "packages": [
                {"ecosystem": k[0], "package": k[1], "version": v}
                for k, v in sorted(running.items())
            ],
            "last_scan_day": last_scan,
        }

    def _snapshot_known_before_advance(self, new_day: int) -> None:
        for known in range(self.accepted_day, new_day):
            if known % 7 == 3:
                for back in world_4.KNOWN:
                    if known >= back:
                        as_of = known - back
                        rows = self._rows_at(as_of)
                        self.knew_rows[(known, as_of)] = rows
                        self.knew_summary[(known, as_of)] = self._compute_summary(as_of, rows)

    def post(self, path: str, token: str, body: dict[str, Any], key: str) -> tuple[int, dict[str, Any]]:
        del token, key
        day = body["day"]
        if day > self.accepted_day:
            self._snapshot_known_before_advance(day)
            self.accepted_day = day
        self.seq += 1
        seq = self.seq
        if path not in ("/plans", "/tokens", "/freezes", "/yanks", "/releases"):
            self._rows_cache.clear()
            self._rows_keys_cache.clear()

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
            return 200, {"yank": {"ecosystem": eco, "package": pkg, "version": orig, "day": day}}

        if path == "/freezes":
            dep_id = body["deployment_id"]
            self.deployments[dep_id]["freezes"].append((body["from"], body["until"]))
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
                "amended_day": None,
                "withdrawn_day": None,
            }
            self.advisories[adv_id] = rec
            self.adv_by_pkg.setdefault(pkey, []).append(adv_id)
            self.revisions[adv_id] = [(day, seq, rec["ranges"], rec["severity"])]
            self._retell_adv(adv_id, (day, seq))
            return 201, {"advisory": dict(rec)}

        if path.startswith("/advisories/") and path.endswith("/amendments"):
            adv_id = path.split("/")[2]
            adv = self.advisories[adv_id]
            if "ranges" in body:
                adv["ranges"] = [dict(r) for r in body["ranges"]]
            if "severity" in body:
                adv["severity"] = body["severity"]
            adv["amended_day"] = day
            self.revisions[adv_id].append((day, seq, adv["ranges"], adv["severity"]))
            self._retell_adv(adv_id, (day, seq))
            return 200, {"advisory": dict(adv)}

        if path.startswith("/advisories/") and path.endswith("/withdrawal"):
            adv_id = path.split("/")[2]
            adv = self.advisories[adv_id]
            adv["withdrawn_day"] = day
            self.gone[adv_id] = (day, seq)
            self._retell_adv(adv_id, (day, seq))
            return 200, {"advisory": dict(adv)}

        if path.startswith("/advisories/") and path.endswith("/exploited"):
            adv_id = path.split("/")[2]
            since = body.get("since", day)
            self.advisories[adv_id]["exploited_day"] = since
            return 200, {"advisory": dict(self.advisories[adv_id])}

        if path == "/acceptances":
            dep_id = body["deployment_id"]
            adv_id = body["advisory_id"]
            until = body["until"]
            self.acceptances.setdefault((dep_id, adv_id), []).append((day, until))
            return 201, {
                "acceptance": {
                    "deployment_id": dep_id,
                    "advisory_id": adv_id,
                    "from": day,
                    "until": until,
                }
            }

        if path.startswith("/deployments/") and path.endswith("/scans"):
            dep_id = path.split("/")[2]
            dep = self.deployments[dep_id]
            running = {
                (row.get("ecosystem", "plain"), row["package"]): row["version"]
                for row in body["packages"]
            }
            prev_scans = self.scans.get(dep_id, [])
            latest = max(((s[0], s[1]) for s in prev_scans), default=(-1, 0))
            self.scans.setdefault(dep_id, []).append((day, seq, running))
            bisect.insort(self.dep_scan_days[dep_id], day)
            self.ran.setdefault(dep_id, set()).update(running)
            if day < self.accepted_day:
                self._rebuild_dep(dep_id)
            else:
                self._moment(dep_id, day, seq, running=running)
            if (day, seq) > latest:
                dep["packages"] = dict(running)
            dep["last_scan_day"] = max(day, dep["last_scan_day"] if dep["last_scan_day"] is not None else -1)
            return 200, {"deployment": self._dep_at(dep_id, self.accepted_day)}

        if path.startswith("/deployments/") and path.endswith("/changes"):
            dep_id = path.split("/")[2]
            dep = self.deployments[dep_id]
            if "criticality" in body:
                dep["criticality"] = body["criticality"]
            if "windows" in body:
                dep["windows"] = list(body["windows"])
            self.settings[dep_id].append((day, dep["criticality"], list(dep["windows"])))
            return 200, {"deployment": self._dep_at(dep_id, self.accepted_day)}

        if path == "/tokens":
            out = {k: v for k, v in body.items() if k != "token"}
            return 200, {"token": out}

        if path == "/plans":
            slots = body["slots"]
            exp_rows = self._rows_at(day)
            hist = {
                "past_plan_slots": list(self.past_plan_slots),
                "past_plans": list(self.past_plans),
                "yanked_releases": {k: list(v) for k, v in self.yanked_strings.items()},
                "release_requires": self.release_requires,
                "acceptances": {k: list(v) for k, v in self.acceptances.items()},
                "dep_scan_days": {k: list(v) for k, v in self.dep_scan_days.items()},
            }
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
            self.past_plans.append({"day": day, "slots": slots, "upgrades": upgrades})
            return 201, {"plan": {"day": day, "slots": slots, "upgrades": upgrades}}

        raise ValueError(f"Unhandled POST path: {path}")

    def get(self, path: str, token: str, **params: Any) -> dict[str, Any]:
        del token
        as_of = params.get("as_of")
        known = params.get("known")

        if path == "/exposures":
            eco = params.get("ecosystem")
            after = params.get("after")
            limit = int(params.get("limit", 100))
            if known is not None:
                rows = self.knew_rows[(int(known), int(as_of))]
                if eco:
                    rows = [r for r in rows if r["ecosystem"] == eco]
                if after:
                    a_dep, a_adv = after.split("/")
                    rows = [r for r in rows if (r["deployment_id"], r["advisory_id"]) > (a_dep, a_adv)]
                page = rows[:limit]
                return {"exposures": page, "has_more": len(rows) > limit}
            target_day = int(as_of) if as_of is not None else self.accepted_day
            rows = self._rows_at(target_day)
            if not eco:
                if after:
                    a_dep, a_adv = after.split("/")
                    keys = self._rows_keys_cache[target_day]
                    idx = bisect.bisect_right(keys, (a_dep, a_adv))
                    page = rows[idx : idx + limit]
                    return {"exposures": page, "has_more": idx + limit < len(rows)}
                page = rows[:limit]
                return {"exposures": page, "has_more": len(rows) > limit}
            rows = [r for r in rows if r["ecosystem"] == eco]
            if after:
                a_dep, a_adv = after.split("/")
                rows = [r for r in rows if (r["deployment_id"], r["advisory_id"]) > (a_dep, a_adv)]
            page = rows[:limit]
            return {"exposures": page, "has_more": len(rows) > limit}

        if path == "/summary":
            if known is not None:
                return dict(self.knew_summary[(int(known), int(as_of))])
            target_day = int(as_of) if as_of is not None else self.accepted_day
            rows = self._rows_at(target_day)
            return self._compute_summary(target_day, rows)

        if path.startswith("/deployments/"):
            dep_id = path.split("/")[2]
            target_day = int(as_of) if as_of is not None else self.accepted_day
            return {"deployment": self._dep_at(dep_id, target_day)}

        if path.startswith("/advisories/"):
            adv_id = path.split("/")[2]
            return {"advisory": dict(self.advisories[adv_id])}

        raise ValueError(f"Unhandled GET path: {path}")


# ---------------------------------------------------------------------------
# Stage 4 Statistical Inference: Team Outages + Deployment Late-Scan Bayes
# ---------------------------------------------------------------------------

LATE_MAX_DAYS = 14
LATE_SCAN_SHARE = 0.08
UPGRADE_FAIL_SHARE = 0.10
UPGRADE_SUCC_SHARE = 1.0 - UPGRADE_FAIL_SHARE
ACCEPTED_DAILY_SHARE = 0.15
LATE_FLAG_SHARE = 0.35


def _infer_stage4_beliefs(
    day: int,
    deployments: dict[str, dict[str, Any]],
    history: dict[str, Any] | None,
    horizon: int,
    mode: str = "semi_markov",  # "none" | "markov" | "semi_markov" | "semi_markov_sharp"
) -> tuple[
    dict[str, float],
    dict[str, list[float]],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], tuple[Any, ...]],
    dict[str, float],
    dict[str, int],
]:
    """Infer team availability today & future days, plus exact per-triple P(still_open) & max attempted target."""
    teams = sorted({dep["team_id"] for dep in deployments.values()})
    default_curve = [1.0] * horizon
    if mode == "none" or not history or not history.get("past_plans") or day <= 0:
        return (
            {t: 1.0 for t in teams},
            {t: list(default_curve) for t in teams},
            {},
            {},
            {t: 0.0 for t in teams},
            {t: 0 for t in teams},
        )

    past_plans = history.get("past_plans") or []
    dep_scan_days_raw = history.get("dep_scan_days") or {}
    dep_last_scan: dict[str, int] = {
        d: (dep["last_scan_day"] if dep["last_scan_day"] is not None else -1)
        for d, dep in deployments.items()
    }

    # Only look back up to 16 days: covers 100% of 14-day late scans AND >2 full 6-day semi-Markov cycles
    start_d = max(0, day - 16)
    plan_by_day_dep: dict[int, dict[str, list[tuple[str, str, tuple[Any, ...]]]]] = {}
    dep_all_plan_days: dict[str, list[int]] = {}
    touched_dep_pkgs: dict[str, set[tuple[str, str]]] = {}

    for pl in past_plans:
        dp = pl["day"]
        if dp >= day or dp < start_d:
            continue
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
            tv_ord = P.order(eco, u["version"])
            by_dep.setdefault(dep_id, []).append((eco, pkg, tv_ord))
            touched_dep_pkgs.setdefault(dep_id, set()).add((eco, pkg))
        for dep_id in by_dep:
            dep_all_plan_days.setdefault(dep_id, []).append(dp)

    # Precompute current reported version orders ONLY for packages that appeared in recent plans
    dep_cur_ords: dict[str, dict[tuple[str, str], tuple[Any, ...]]] = {}
    dep_scan_sets: dict[str, set[int]] = {}
    for dep_id, pset in touched_dep_pkgs.items():
        d_pkgs = deployments[dep_id]["packages"]
        co: dict[tuple[str, str], tuple[Any, ...]] = {}
        for k in pset:
            v = d_pkgs.get(k)
            if v is not None:
                co[k] = P.order(k[0], v)
        dep_cur_ords[dep_id] = co
        dep_scan_sets[dep_id] = set(dep_scan_days_raw.get(dep_id, ()))

    # Per (day_p, team_id) compute log-likelihood ratio of observations under AVAIL vs OUTAGE
    # obs_ll[(dp, team_id)] = (log P(obs | AVAIL), log P(obs | OUTAGE), n_conf, n_fail_or_unconf)
    team_day_ll: dict[tuple[int, str], list[float]] = {}
    # Track exact per-day team confirmation/failure counts for cross-team sync
    day_team_evidence: dict[int, dict[str, tuple[int, int]]] = {}

    for dp, by_dep in plan_by_day_dep.items():
        age = day - (dp + 1)  # 0 on day dp+1
        s_delay = max(0.0, (LATE_MAX_DAYS - age) / float(LATE_MAX_DAYS)) if age < LATE_MAX_DAYS else 0.0
        for dep_id, ulist in by_dep.items():
            team_id = deployments[dep_id]["team_id"]
            scan_set = dep_scan_sets.get(dep_id, set())
            last_s = dep_last_scan[dep_id]
            cur_ords = dep_cur_ords[dep_id]
            k = len(ulist)
            # Check if ANY upgraded package on dep_id currently meets/exceeds target
            n_reached = 0
            for eco, pkg, tv_ord in ulist:
                c_ord = cur_ords.get((eco, pkg))
                if c_ord is not None and c_ord >= tv_ord:
                    n_reached += 1

            # Check if dep_id could have been scan-locked BEFORE dp+1
            # (an earlier plan within [dp-13, dp-1] without a scan in (t_prev, dp])
            maybe_prelocked = False
            if (dp + 1) not in scan_set:
                for t_prev in dep_all_plan_days.get(dep_id, ()):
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
                # Scan dated dp+1 arrived AND upgraded package(s) reached target!
                # Under AVAIL: prob = p_any_succ * (1 - LATE_SCAN_SHARE + LATE_SCAN_SHARE * (1 - s_delay))
                p_scan_seen = 1.0 - LATE_SCAN_SHARE * s_delay
                p_av = max(1e-4, p_any_succ * p_scan_seen)
                # Under OUTAGE: only possible via rare independent deploy on exact pkg (~0.0025 * k)
                p_out = min(0.05, 0.0025 * k)
                ll_av = math.log(p_av)
                ll_out = math.log(p_out)
                ev_c = 1
            elif last_s >= dp + 1 and n_reached == 0:
                # Scanned on or after dp+1 and STILL below target -> 100% failed!
                ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k))
                ll_out = 0.0  # log(1.0)
                ev_f = 1
            elif last_s >= dp + 1 and (dp + 1) not in scan_set and not maybe_prelocked:
                # Later scan occurred (possibly after a later retry), NO scan on dp+1, not prelocked -> failed on dp!
                # Small chance of late scan still arriving? No, last_s >= dp+1 rules out pending from dp+1.
                ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k + 0.01))
                ll_out = 0.0
                ev_f = 1
            elif last_s < dp + 1:
                if age >= LATE_MAX_DAYS:
                    # Late scan window expired -> definitely failed!
                    ll_av = math.log(max(1e-6, UPGRADE_FAIL_SHARE ** k))
                    ll_out = 0.0
                    ev_f = 1
                else:
                    # No scan yet, still within 14d late scan window
                    p_no_scan_av = (UPGRADE_FAIL_SHARE ** k) + p_any_succ * LATE_SCAN_SHARE * s_delay
                    if maybe_prelocked:
                        # Already possibly locked by an earlier attempt -> weaker evidence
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

    # Compute fleet-level synchronous outage signal per day dp
    # (how many OTHER teams showed strong failure evidence vs confirmation on dp)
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

    team_p_avail_today: dict[str, float] = {}
    team_p_avail_curve: dict[str, list[float]] = {}
    team_p_avail_hist: dict[tuple[str, int], float] = {}
    team_out_latest: dict[str, float] = {}
    team_run_len_est: dict[str, int] = {}

    if mode == "markov":
        # H2/H3/H4: 2-state sticky Markov HMM per team
        p_a2o = 0.05
        p_o2o = 0.76
        for tid in teams:
            b_av = 0.94
            b_out = 0.06
            for dp in range(start_d, day):
                # Predict step from dp-1 to dp
                if dp > start_d:
                    nb_av = b_av * (1.0 - p_a2o) + b_out * (1.0 - p_o2o)
                    nb_out = b_av * p_a2o + b_out * p_o2o
                    b_av, b_out = nb_av, nb_out
                # Observation update on dp
                ll = team_day_ll.get((dp, tid))
                if ll is not None:
                    m_ll = max(ll[0], ll[1])
                    w_av = b_av * math.exp(ll[0] - m_ll)
                    w_out = b_out * math.exp(ll[1] - m_ll)
                    s_w = w_av + w_out
                    if s_w > 0.0:
                        b_av, b_out = w_av / s_w, w_out / s_w
                team_p_avail_hist[(tid, dp)] = b_av

            team_out_latest[tid] = b_out
            # Project forward to `day` and `day + dt`
            curve: list[float] = []
            c_av, c_out = b_av, b_out
            for _dt in range(horizon):
                c_av, c_out = (
                    c_av * (1.0 - p_a2o) + c_out * (1.0 - p_o2o),
                    c_av * p_a2o + c_out * p_o2o,
                )
                curve.append(c_av)
            team_p_avail_today[tid] = curve[0]
            team_p_avail_curve[tid] = curve
            team_run_len_est[tid] = 2 if b_out > 0.5 else 0
    else:
        # H5/H6: Semi-Markov Run-Length Outage Filter with Cross-Team Sync!
        # States: 0 = AVAIL, 1..MAX_R = OUTAGE day r (1-indexed run length)
        # Duration distribution peaked at 4 days: hazard of recovering after day r:
        # r=1 -> 0.04, r=2 -> 0.06, r=3 -> 0.12, r=4 -> 0.88, r=5 -> 0.80, r=6 -> 0.70
        MAX_R = 6
        if mode == "semi_markov_sharp":
            recover_haz = (0.0, 0.015, 0.025, 0.04, 0.90, 0.85, 0.75)
            base_onset = 0.035
        else:
            recover_haz = (0.0, 0.04, 0.06, 0.12, 0.88, 0.80, 0.70)
            base_onset = 0.042

        # First pass: compute per-team semi-Markov forward belief + detect onset days
        # Also track if a co-outage team recovered on day dp to boost synchronous recovery
        team_states_by_day: dict[str, list[list[float]]] = {}
        for tid in teams:
            # State vector [AVAIL, OUT_1, OUT_2, ..., OUT_MAX_R]
            st = [0.95] + [0.05 / MAX_R] * MAX_R
            hist_st: list[list[float]] = []
            for dp in range(start_d, day):
                if dp > start_d:
                    # Cross-team synchronous onset boost ONLY when fleet failure signal JUMPS on dp
                    sig = fleet_out_signal.get(dp, 0.0)
                    prev_sig = fleet_out_signal.get(dp - 1, 0.0)
                    sig_jump = sig - prev_sig
                    onset = base_onset + (0.16 if sig_jump >= 0.25 else (0.06 if sig_jump >= 0.12 else 0.0))
                    nst = [0.0] * (MAX_R + 1)
                    nst[0] = st[0] * (1.0 - onset)
                    nst[1] = st[0] * onset
                    for r in range(1, MAX_R + 1):
                        h_r = recover_haz[r]
                        nst[0] += st[r] * h_r
                        next_r = min(MAX_R, r + 1)
                        nst[next_r] += st[r] * (1.0 - h_r)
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

        # Cross-team synchronous recovery check on day - 1:
        # If another team that was in OUT_{r} (r >= 3) on day - 2 CONFIRMED on day - 1,
        # boost recovery probability for teams that share the same outage phase!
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
            st = list(team_states_by_day[tid][-1]) if team_states_by_day[tid] else ([0.95] + [0.05 / MAX_R] * MAX_R)
            if sync_recover_boost and sum(st[3:]) > 0.45:
                # Synchronous co-outage partner recovered yesterday -> accelerate recovery if no fresh fail yesterday
                te_last = day_team_evidence.get(day - 1, {}).get(tid, (0, 0))
                if te_last[1] == 0:
                    shift = 0.55 * sum(st[3:])
                    for r in range(3, MAX_R + 1):
                        st[r] *= 0.45
                    st[0] += shift
                    tot = sum(st)
                    if tot > 0.0:
                        st = [x / tot for x in st]

            team_out_latest[tid] = 1.0 - st[0]
            best_r = max(range(MAX_R + 1), key=lambda r: st[r])
            team_run_len_est[tid] = best_r

            # Project forward using exact semi-Markov transition matrix for dt = 0..H-1
            curve = []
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

    # Now compute P(still_open | no confirming scan) per (dep_id, eco, pkg) and max pending target ord
    triple_p_open: dict[tuple[str, str, str], float] = {}
    triple_pending_target: dict[tuple[str, str, str], tuple[Any, ...]] = {}

    if mode == "markov":
        # H2/H3/H4 baseline: simple single-attempt late-scan discounting
        for dep_id, d_plans in dep_all_plan_days.items():
            last_s = dep_last_scan[dep_id]
            team_id = deployments[dep_id]["team_id"]
            cur_ords = dep_cur_ords[dep_id]
            unresolved_days = [
                dp for dp in d_plans if dp >= last_s and (day - (dp + 1)) < LATE_MAX_DAYS
            ]
            if not unresolved_days:
                continue
            for dp in unresolved_days:
                p_av = team_p_avail_hist.get((team_id, dp), 0.95)
                age = day - (dp + 1)
                s_del = max(0.0, (LATE_MAX_DAYS - age) / float(LATE_MAX_DAYS))
                for eco, pkg, tv_ord in plan_by_day_dep[dp][dep_id]:
                    c_ord = cur_ords.get((eco, pkg))
                    if c_ord is not None and c_ord >= tv_ord:
                        continue
                    p_succ = UPGRADE_SUCC_SHARE * p_av
                    p_fail = 1.0 - p_succ
                    p_late = p_succ * LATE_SCAN_SHARE * s_del
                    p_still = p_fail / max(1e-9, p_fail + p_late)
                    tk = (dep_id, eco, pkg)
                    if tk not in triple_p_open or p_still < triple_p_open[tk]:
                        triple_p_open[tk] = p_still
                        triple_pending_target[tk] = tv_ord
    else:
        # H5/H6/H7: EXACT deployment-level multi-attempt, multi-package scan-lock Bayes posterior!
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

    return (
        team_p_avail_today,
        team_p_avail_curve,
        triple_p_open,
        triple_pending_target,
        team_out_latest,
        team_run_len_est,
    )


# ---------------------------------------------------------------------------
# Generalized Stage 4 Context Supporting H1..H6 Ablations
# ---------------------------------------------------------------------------


class Stage4Context(P._Stage3Context):
    """Stage 4 solver context extending Stage 3 with configurable Stage 4 models for H1..H6."""

    def __init__(
        self,
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None,
        *,
        horizon: int = P.DEFAULT_HORIZON,
        alpha: float = P.DEFAULT_ALPHA,
        belief_mode: str = "semi_markov",       # "none" | "markov" | "semi_markov"
        use_late_exploit: bool = True,
        use_acceptance_disc: bool = True,
        use_amendment_cliff: bool = True,
        use_stochastic_retry: bool = True,
        use_future_outage_proj: bool = True,
        use_voi_probe: bool = True,
        use_outage_aware_rule4: bool = True,
    ) -> None:
        # Filter out withdrawn advisories defensively
        active_advs = {
            aid: adv for aid, adv in advisories.items() if adv.get("withdrawn_day") is None
        }
        # Track accepted_until per (dep_id, adv_id) and keep only unaccepted or soon-expiring
        self.all_open_exposures = open_exposures
        self.unaccepted_exposures = [
            e for e in open_exposures
            if e.get("accepted_until") is None and e["advisory_id"] in active_advs
        ]
        self.use_late_exploit = use_late_exploit
        self.use_acceptance_disc = use_acceptance_disc
        self.use_amendment_cliff = use_amendment_cliff
        self.use_stochastic_retry = use_stochastic_retry
        self.use_future_outage_proj = use_future_outage_proj
        self.use_voi_probe = use_voi_probe
        self.use_outage_aware_rule4 = use_outage_aware_rule4
        self.belief_mode = belief_mode

        (
            self.team_p_avail_today,
            self.team_p_avail_curve,
            self.triple_p_open,
            self.triple_pending_target,
            self.team_out_latest,
            self.team_run_len_est,
        ) = _infer_stage4_beliefs(day, deployments, history, horizon, mode=belief_mode)

        # Call parent init using unaccepted exposures for reactive planning (accepted exposures
        # have 0 weight for 30 days, well past H=14; we handle expiring acceptances if any)
        active_exps = [
            e for e in open_exposures
            if e["advisory_id"] in active_advs
            and (e.get("accepted_until") is None or e["accepted_until"] < day + horizon)
        ]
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
        self._stage4_adv_daily_cache: dict[tuple[str, int, int, int | None], tuple[list[float], float]] = {}

    def get_exp_pref_curve(
        self,
        aid: str,
        opened_day: int,
        fix_by: int,
        accepted_until: int | None,
    ) -> tuple[list[float], float]:
        """Return (prefix_sum_weight[0..H], tail_daily_weight) per unit criticality * COST_SCALE."""
        ck = (aid, opened_day, fix_by, accepted_until)
        cached = self._stage4_adv_daily_cache.get(ck)
        if cached is not None:
            return cached

        adv = self.advisories[aid]
        sev = adv["severity"]
        ed = adv.get("exploited_day")
        h = self.horizon
        day = self.day

        # 1. Expected exploit multiplier for dt = 0..H-1 (including truth=True late flags!)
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
                if self.use_late_exploit and age >= 1:
                    max_u = min(6, age - 1)
                    for u in range(max_u + 1):
                        k_day = age - u
                        p_k = math.exp(-(k_day - 1) * inv_tau) - math.exp(-k_day * inv_tau)
                        p_already += p * p_k * LATE_FLAG_SHARE * ((7 - u) / 7.0)
                denom = p_never + p_already + p_fut
                exp_mult = [1.0 + 9.0 * ((p_already + p_fut * self.decay[dt]) / denom) for dt in range(h)]
                p_ex_tail = (p_already + p_fut * (1.0 - math.exp(-h * inv_tau))) / denom
                exp_mult_tail = 1.0 + 9.0 * p_ex_tail

        # 2. Acceptance survival & accepted_until window zeroing
        acc_surv = [1.0] * h
        acc_surv_tail = 1.0
        if accepted_until is not None:
            for dt in range(h):
                if day + dt <= accepted_until:
                    acc_surv[dt] = 0.0
            if day + h <= accepted_until:
                acc_surv_tail = 0.0
        if self.use_acceptance_disc and sev < 40:
            cur_s = 1.0
            for dt in range(1, h):
                d_abs = day + dt
                if accepted_until is not None and d_abs <= accepted_until:
                    acc_surv[dt] = 0.0
                    continue
                if d_abs >= opened_day + 7:
                    cur_s *= (1.0 - ACCEPTED_DAILY_SHARE)
                acc_surv[dt] = cur_s
            acc_surv_tail = (
                cur_s * (1.0 - ACCEPTED_DAILY_SHARE) if (day + h >= opened_day + 7) else cur_s
            ) * 0.55

        # 3. Amendment SLA-cliff & withdrawal expectation (unamended advisories with age < 20)
        adv_age = max(0, day - adv["published_day"])
        withdraw_surv = [1.0] * h
        withdraw_surv_tail = 1.0
        cliff_boost = [0.0] * h
        if self.use_amendment_cliff and adv.get("amended_day") is None and adv_age < 20:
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

        # 4. Precompute prefix sums ONCE per (aid, opened_day, fix_by, accepted_until)
        base = float(sev * P.COST_SCALE)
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
        self._stage4_adv_daily_cache[ck] = res
        return res

    def eval_closure(
        self,
        dep_id: str,
        eco: str,
        closure: tuple[tuple[str, tuple[Any, ...], str], ...],
    ) -> tuple[int, list[tuple[int, int]], dict[int, int], int] | None:
        """Ultra-fast Stage 4 stochastic expected horizon loss curve evaluation."""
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

        # Ultra-fast path: single-package, single-exposure, 0-hit closure (no range(h) loop!)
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
                    # Only discount if pending target actually closes aid0 (amendment-safe!)
                    if aid0 in self.get_hits((eco, pkg0), self.triple_pending_target[tk0]):
                        p_open = 1.0
                pref0, tw0 = self.get_exp_pref_curve(
                    aid0, e0["opened_day"], e0["fix_by"], e0.get("accepted_until")
                )
                scale = crit * p_open
                gain_h = pref0[h] * scale
                if gain_h <= 1.0:
                    self._closure_eval_cache[cck] = None
                    return None
                extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
                overflow_f = gain_h + max(0.0, tw0 * scale) * extra_tail
                p_curve = self.team_p_avail_curve.get(team_id)
                opts_list: list[tuple[int, int]] = []
                cmap: dict[int, int] = {}
                if self.use_stochastic_retry:
                    m = len(feas)
                    v_next = overflow_f
                    v_arr = [0] * m
                    for i in range(m - 1, -1, -1):
                        t_i = feas[i]
                        if self.use_future_outage_proj and p_curve is not None:
                            p_av_i = p_curve[t_i]
                        elif t_i == 0 and p_curve is not None:
                            p_av_i = p_curve[0]
                        else:
                            p_av_i = 1.0
                        p_i = UPGRADE_SUCC_SHARE * p_av_i
                        v_next = p_i * (pref0[t_i] * scale) + (1.0 - p_i) * v_next
                        v_arr[i] = int(round(v_next))
                    for i, t_i in enumerate(feas):
                        v_ct = v_arr[i]
                        opts_list.append((t_i, v_ct))
                        cmap[t_i] = v_ct
                else:
                    p_av_0 = self.team_p_avail_today.get(team_id, 1.0)
                    for t_i in feas:
                        if t_i == 0:
                            c_next = (pref0[feas[1]] * scale) if len(feas) > 1 else overflow_f
                            v_ct = int(round((1.0 - p_av_0) * c_next))
                        else:
                            v_ct = int(round(pref0[t_i] * scale))
                        opts_list.append((t_i, v_ct))
                        cmap[t_i] = v_ct
                adv0 = self.advisories[aid0]
                today_net = (
                    int(
                        round(
                            p_open
                            * P.exposure_weight(
                                crit, adv0["severity"], adv0.get("exploited_day"), self.day, e0["fix_by"]
                            )
                        )
                    )
                    if e0.get("accepted_until") is None
                    else 0
                )
                res0 = (int(round(overflow_f)), opts_list, cmap, today_net)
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

        # Only evaluate prefix sum at needed points: feas + [h]!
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
                        * P.exposure_weight(
                            crit, adv["severity"], adv.get("exploited_day"), self.day, e["fix_by"]
                        )
                    )
                )

        for aid in opened_aids:
            adv = self.advisories[aid]
            fb_new = P.fix_by_for(self.day, adv["severity"])
            p_arr, tw = self.get_exp_pref_curve(aid, self.day, fb_new, None)
            terms.append((p_arr, -float(crit)))
            tail_daily -= tw * crit
            today_net -= P.exposure_weight(
                crit, adv["severity"], adv.get("exploited_day"), self.day, fb_new
            )

        gain_h = sum(p_arr[h] * sc for p_arr, sc in terms)
        if gain_h <= 1.0:
            self._closure_eval_cache[cck] = None
            return None

        extra_tail = float(next_dt - h) + avg_gap * 0.5 if (feas == [0] and next_dt > h) else avg_gap
        overflow_f = gain_h + max(0.0, tail_daily) * extra_tail

        p_curve = self.team_p_avail_curve.get(team_id)
        opts_list = []
        cmap = {}

        if self.use_stochastic_retry:
            m = len(feas)
            v_next = overflow_f
            v_arr = [0] * m
            for i in range(m - 1, -1, -1):
                t_i = feas[i]
                pt = sum(p_arr[t_i] * sc for p_arr, sc in terms)
                if self.use_future_outage_proj and p_curve is not None:
                    p_av_i = p_curve[t_i]
                elif t_i == 0 and p_curve is not None:
                    p_av_i = p_curve[0]
                else:
                    p_av_i = 1.0
                p_i = UPGRADE_SUCC_SHARE * p_av_i
                v_next = p_i * pt + (1.0 - p_i) * v_next
                v_arr[i] = int(round(v_next))
            for i, t_i in enumerate(feas):
                v_ct = v_arr[i]
                opts_list.append((t_i, v_ct))
                cmap[t_i] = v_ct
        else:
            p_av_0 = self.team_p_avail_today.get(team_id, 1.0)
            for t_i in feas:
                if t_i == 0:
                    c_next = sum(p_arr[feas[1]] * sc for p_arr, sc in terms) if len(feas) > 1 else overflow_f
                    v_ct = int(round((1.0 - p_av_0) * c_next))
                else:
                    v_ct = int(round(sum(p_arr[t_i] * sc for p_arr, sc in terms)))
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
        """Exact Stage 4 Rule 4 fill: ONLY counts unaccepted open exposures; ranks by expected value."""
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
                P.exposure_weight(
                    dep["criticality"], adv["severity"], adv.get("exploited_day"), self.day, exp["fix_by"]
                )
            )
            if self.use_outage_aware_rule4:
                p_open = self.triple_p_open.get((dep_id, eco, pkg), 1.0)
                p_av = self.team_p_avail_today.get(dep["team_id"], 1.0)
                w *= p_open * (0.05 + 0.95 * p_av)
            cands.append((-w, dep_id, adv_id, eco, pkg, P.order(eco, running)))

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
                    pr = P._parse_ranges(eco, self.advisories[adv_id]["ranges"])
                    parsed_adv[adv_id] = pr
                rels = self.sorted_rels.get((eco, pkg), ())
                padvs = self.get_pkg_advs((eco, pkg))
                raw_closers: list[tuple[int, int, tuple[Any, ...], str]] = []
                for idx, (vo, vs) in enumerate(rels):
                    if vo <= run_ord or P.version_in_parsed_ranges(vo, pr):
                        continue
                    hits = 0
                    for _a, _ad, apr in padvs:
                        if P.version_in_parsed_ranges(vo, apr):
                            hits += 1
                    # Prefer 0-hit, NEWEST release (-idx) to immunize against fixed-widening amendments
                    raw_closers.append((hits, -idx, vo, vs))
                if not raw_closers:
                    continue
                raw_closers.sort()
                closers = [(vo, vs) for _, _, vo, vs in raw_closers]

                er, rv = self.get_dep_maps(dep_id)
                eco_run = er.get(eco, {})
                eco_rv = rv.get(eco, {})
                existing = dep_moved.get((dep_id, eco), {})

                bundle = P._find_closure_exact(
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
        """Commit selected actions safely, piggyback 0-slot closures (including free VoI probes),
        enforce exact Stage 4 Rule 4, and fill spare slots safely."""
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
            if P._first_broken_req(eco, eco_run, rv.get(eco, {}), trial, self.req_index) is not None:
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
        # (Also acts as FREE VoI probe for outage/uncertain teams!)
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

        # 5. Rule-3-safe 0-slot preventive piggybacking & outage-aware spare-slot fill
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
        """Stage 4 preventive: allow 0-slot piggybacking for ALL teams (free VoI probe!),
        and weight spare paid slots by team availability & non-locked status."""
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
                    if P._first_broken_req(eco, er[eco], eco_rv_map, trial, self.req_index) is not None:
                        continue
                if eco == "plain":
                    if p_av >= 0.45 and p_open >= 0.5:
                        prev_plains.append((val, dep_id, eco, pkg, safe_str, safe_ord))
                else:
                    prev_bundles.setdefault((eco, pkg, safe_str, safe_ord), []).append((dep_id, val))

        # 0-slot preventive piggybacking for ALL teams (gives free VoI probe on outage teams too!)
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
# Parameterized Stage 4 Solver Engine (powers H1, H2, H3, H4, H5, H6)
# ---------------------------------------------------------------------------


def _solve_stage4_variant(
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
    history: dict[str, Any] | None = None,
    *,
    belief_mode: str = "semi_markov",
    use_late_exploit: bool = True,
    use_acceptance_disc: bool = True,
    use_amendment_cliff: bool = True,
    use_stochastic_retry: bool = True,
    use_future_outage_proj: bool = True,
    use_voi_probe: bool = True,
    use_outage_aware_rule4: bool = True,
    use_stochastic_cohort: bool = True,
    voi_weight: float = 0.25,
) -> list[dict[str, str]]:
    if slots <= 0:
        return []

    ctx = Stage4Context(
        day=day,
        slots=slots,
        deployments=deployments,
        releases=releases,
        advisories=advisories,
        open_exposures=open_exposures,
        history=history,
        belief_mode=belief_mode,
        use_late_exploit=use_late_exploit,
        use_acceptance_disc=use_acceptance_disc,
        use_amendment_cliff=use_amendment_cliff,
        use_stochastic_retry=use_stochastic_retry,
        use_future_outage_proj=use_future_outage_proj,
        use_voi_probe=use_voi_probe,
        use_outage_aware_rule4=use_outage_aware_rule4,
    )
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

    # Optional VoI Probe bonus (H5/H6/H7): for teams exiting an outage (uncertain availability)
    # with large eligible backlog today, boost the SINGLE best 1-slot candidate of that team.
    voi_lo = 0.25 if belief_mode == "semi_markov_sharp" else 0.12
    if use_voi_probe and belief_mode != "none":
        team_backlog: dict[str, float] = {}
        for j, (dep_id, _cl) in enumerate(ssp_meta):
            if dep_id in ctx.eligible_today:
                ov_j, opts_j = ssp_opts[j]
                if opts_j and opts_j[0][0] == 0:
                    tid = deployments[dep_id]["team_id"]
                    p_av = ctx.team_p_avail_today.get(tid, 1.0)
                    if voi_lo <= p_av <= 0.80:
                        next_c = opts_j[1][1] if len(opts_j) > 1 else ov_j
                        raw_sav = max(0.0, (next_c - opts_j[0][1]) / max(0.05, p_av))
                        team_backlog[tid] = team_backlog.get(tid, 0.0) + raw_sav
        for gid, dep_id in enumerate(group_dep):
            if dep_id in ctx.eligible_today:
                tid = deployments[dep_id]["team_id"]
                p_av = ctx.team_p_avail_today.get(tid, 1.0)
                if voi_lo <= p_av <= 0.80:
                    team_backlog[tid] = team_backlog.get(tid, 0.0) + group_ov[gid] * 0.25

        # Apply VoI bonus to the single highest-gain Day-0 1-slot plain job per uncertain team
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
            voi_bonus = int(round(voi_weight * p_av * (1.0 - p_av) * team_backlog[tid]))
            if voi_bonus > 0:
                ov_j, opts_j = ssp_opts[j]
                new_opts = [(0, max(0, opts_j[0][1] - voi_bonus))] + opts_j[1:]
                ssp_opts[j] = (ov_j, new_opts)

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
    ssp = P._IncrementalSSP(ssp_opts, ctx.caps, h)
    slot_price = ssp.exact_slot_prices()

    group_cur = list(group_ov)
    # Track per-group stochastic failure survival when use_stochastic_cohort is enabled:
    # If an action set opens on day t_0 with success prob p_0 < 1, the remaining (1 - p_0)
    # of that group STILL benefits from opening again on a later day t_1 > t_0!
    group_best_t = [h] * len(group_ov)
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
                        group_best_t[gid] = t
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
    v_plain_ssp, plain_jobs_at, fut_prices = P._plain_ssp_curve(ssp_opts, rem_future_caps, h, slots)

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

        if aid in day_active_asets[0] or use_stochastic_cohort:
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


# ---------------------------------------------------------------------------
# Named Hypotheses C0, H1..H6
# ---------------------------------------------------------------------------


def policy_c0(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return P.baseline_starting_policy(*args, **kwargs)


def policy_h1(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="none",
        use_late_exploit=False,
        use_acceptance_disc=True,
        use_amendment_cliff=False,
        use_stochastic_retry=False,
        use_future_outage_proj=False,
        use_voi_probe=False,
        use_outage_aware_rule4=False,
        use_stochastic_cohort=False,
    )


def policy_h2(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="markov",
        use_late_exploit=False,
        use_acceptance_disc=True,
        use_amendment_cliff=False,
        use_stochastic_retry=False,
        use_future_outage_proj=False,
        use_voi_probe=False,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=False,
    )


def policy_h3(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="markov",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=True,
        use_future_outage_proj=False,
        use_voi_probe=False,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=False,
    )


def policy_h4(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="markov",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=True,
        use_future_outage_proj=True,
        use_voi_probe=False,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
    )


def policy_h5(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=True,
        use_future_outage_proj=False,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=False,
        voi_weight=0.25,
    )


def policy_h6(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=True,
        use_future_outage_proj=True,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
        voi_weight=0.25,
    )


def policy_h7a(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov_sharp",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=True,
        use_future_outage_proj=True,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
        voi_weight=0.20,
    )


def policy_h7b(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov_sharp",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=True,
        use_stochastic_retry=False,
        use_future_outage_proj=False,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
        voi_weight=0.20,
    )


def policy_h7c(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov_sharp",
        use_late_exploit=True,
        use_acceptance_disc=True,
        use_amendment_cliff=False,
        use_stochastic_retry=True,
        use_future_outage_proj=True,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
        voi_weight=0.20,
    )


def policy_h7d(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return _solve_stage4_variant(
        *args,
        **kwargs,
        belief_mode="semi_markov_sharp",
        use_late_exploit=False,
        use_acceptance_disc=True,
        use_amendment_cliff=False,
        use_stochastic_retry=False,
        use_future_outage_proj=False,
        use_voi_probe=True,
        use_outage_aware_rule4=True,
        use_stochastic_cohort=True,
        voi_weight=0.20,
    )


def policy_prod(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
    return P.build_plan(*args, **kwargs)


POLICIES: dict[str, PlannerFn] = {
    "C0": policy_c0,
    "H1": policy_h1,
    "H2": policy_h2,
    "H3": policy_h3,
    "H4": policy_h4,
    "H5": policy_h5,
    "H6": policy_h6,
    "H7a": policy_h7a,
    "H7b": policy_h7b,
    "H7c": policy_h7c,
    "H7d": policy_h7d,
    "PROD": policy_prod,
}


# ---------------------------------------------------------------------------
# Parallel Trial Runner with Full `world_4.audit` Verification
# ---------------------------------------------------------------------------


def run_quarter(
    quarter: dict[str, Any],
    planner_fn: PlannerFn,
    *,
    do_audit: bool = True,
) -> dict[str, Any]:
    """Run a single Stage 4 quarter through official world_4.World (+ optional world_4.audit)."""
    svc = LocalService4(planner_fn)
    world = world_4.World(quarter, svc, stage=4)
    res = world.play()
    if do_audit:
        world_4.audit(world)
    times = sorted(svc.plan_times_ms)
    n_t = len(times)
    p50 = times[n_t // 2] if n_t else 0.0
    p95 = times[min(n_t - 1, int(0.95 * n_t))] if n_t else 0.0
    p99 = times[min(n_t - 1, int(0.99 * n_t))] if n_t else 0.0
    tmax = times[-1] if n_t else 0.0
    return {
        "loss": res.loss,
        "days": res.days,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "max_ms": round(tmax, 2),
        "audit_ok": True,
    }


def run_one_trial(
    policy_name: str,
    profile: str,
    seed: int,
    *,
    largest: bool = False,
    run_audit: bool = True,
) -> dict[str, Any]:
    fn = POLICIES[policy_name]
    if largest:
        size = world_4.largest(profile)
        quarter = world_4.make_quarter(seed, profile=profile, **size)
    else:
        quarter = world_4.make_quarter(seed, profile=profile)

    out = run_quarter(quarter, fn, do_audit=run_audit)
    return {
        "policy": policy_name,
        "profile": profile,
        "seed": seed,
        "largest": largest,
        **out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 multi-profile planner benchmark")
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["C0", "H1", "H2", "H3", "H4", "H5", "H6"],
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(world_4.PROFILES),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[4101, 4102, 4103, 4104, 4105],
    )
    parser.add_argument("--largest", action="store_true")
    parser.add_argument("--no-audit", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    tasks = [
        (pol, prof, seed)
        for prof in args.profiles
        for seed in args.seeds
        for pol in args.policies
    ]
    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                run_one_trial,
                pol,
                prof,
                seed,
                largest=args.largest,
                run_audit=not args.no_audit,
            ): (pol, prof, seed)
            for pol, prof, seed in tasks
        }
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done_n += 1
            print(
                f"[{done_n}/{len(tasks)}] {r['policy']:<4} {r['profile']:<11} s={r['seed']} "
                f"loss={r['loss']/1e6:6.2f}M p99={r['p99_ms']:5.1f}ms max={r['max_ms']:5.1f}ms",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start

    # Index C0 losses for quarter_score computation
    c0_loss: dict[tuple[str, int], int] = {
        (r["profile"], r["seed"]): r["loss"] for r in results if r["policy"] == "C0"
    }

    print(
        f"\nStage 4 Multi-Profile Benchmark ({len(args.seeds)} seeds, "
        f"largest={args.largest}, audit={not args.no_audit}) completed in {elapsed:.1f}s\n"
    )
    header = f"{'Policy':<8} | " + " | ".join(f"{p:>15}" for p in args.profiles) + f" | {'MeanScore':>9} | {'MaxP99ms':>8}"
    print(header)
    print("-" * len(header))

    summary_rows: dict[str, dict[str, Any]] = {}
    for pol in args.policies:
        prof_scores: dict[str, float] = {}
        prof_losses: dict[str, float] = {}
        max_p99 = 0.0
        for prof in args.profiles:
            sub = [r for r in results if r["policy"] == pol and r["profile"] == prof]
            losses = [r["loss"] for r in sub]
            scores = [
                held.quarter_score(r["loss"], c0_loss[(prof, r["seed"])])
                for r in sub
                if (prof, r["seed"]) in c0_loss
            ]
            prof_losses[prof] = statistics.mean(losses) if losses else 0.0
            prof_scores[prof] = statistics.mean(scores) if scores else 0.0
            for r in sub:
                if r["p99_ms"] > max_p99:
                    max_p99 = r["p99_ms"]
        mean_sc = statistics.mean(prof_scores.values()) if prof_scores else 0.0
        summary_rows[pol] = {
            "profile_scores": prof_scores,
            "profile_losses": prof_losses,
            "mean_score": round(mean_sc, 2),
            "max_p99_ms": round(max_p99, 2),
        }
        cols = " | ".join(
            f"{prof_scores[p]:6.2f} ({prof_losses[p]/1e6:5.2f}M)" for p in args.profiles
        )
        print(f"{pol:<8} | {cols} | {mean_sc:9.2f} | {max_p99:8.2f}")

    if args.json_out:
        pathlib.Path(args.json_out).write_text(
            json.dumps({"results": results, "summary": summary_rows}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
