"""Unit, invariant, adversarial bottleneck, and max-scale latency tests for Stage 1 planner."""
from __future__ import annotations

import copy
import pathlib
import sys
import time
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HARNESS_TEST_DIR = pathlib.Path(
    "/home/johnmok/.local/share/band/buildathon-ws/starfield-buildathon-2026/challenges/exposure/test"
)
if str(REPO_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "app"))
if str(HARNESS_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_TEST_DIR))

import planner  # type: ignore  # noqa: E402
import world_1  # type: ignore  # noqa: E402


def _assert_plan_invariants(
    upgrades: list[dict[str, str]],
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[str, list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
) -> None:
    """Assert Spec §1 Rules 3 & 4 and frozen output contract."""
    assert isinstance(upgrades, list)
    assert len(upgrades) <= slots
    dow = day % 7
    seen_pairs: set[tuple[str, str]] = set()
    rel_sets = {pkg: set(vers) for pkg, vers in releases.items()}

    for u in upgrades:
        assert set(u.keys()) == {"deployment_id", "package", "version"}
        dep_id, pkg, target = u["deployment_id"], u["package"], u["version"]
        assert dep_id in deployments
        dep = deployments[dep_id]
        assert dow in dep["windows"], f"{dep_id} outside window on day {day}"
        assert pkg in dep["packages"], f"{dep_id} does not run {pkg}"
        running = dep["packages"][pkg]
        assert target in rel_sets.get(pkg, set()), f"{pkg} {target} not released"
        assert world_1.version(target) > world_1.version(running), (
            f"{pkg} {target} not newer than {running}"
        )
        pair = (dep_id, pkg)
        assert pair not in seen_pairs, f"Duplicate upgrade for {pair}"
        seen_pairs.add(pair)

    # Rule 4: if fewer than slots upgrades, no remaining in-window open exposure is closable
    if len(upgrades) < slots:
        for exp in open_exposures:
            dep_id = exp["deployment_id"]
            pkg = exp["package"]
            if (dep_id, pkg) in seen_pairs:
                continue
            dep = deployments[dep_id]
            if dow not in dep["windows"]:
                continue
            running = dep["packages"][pkg]
            adv = advisories[exp["advisory_id"]]
            closers = [
                v
                for v in releases.get(pkg, [])
                if world_1.version(v) > world_1.version(running)
                and not world_1.inside(v, adv["ranges"])
            ]
            assert not closers, (
                f"Rule 4 violated: {len(upgrades)} < {slots} slots while "
                f"({dep_id}, {pkg}) has closable exposure {exp['advisory_id']} via {closers[0]}"
            )


# ---------------------------------------------------------------------------
# Basic edge cases, immutability, determinism, numeric semver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_zero_slots_and_empty_state(fn):
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {"liba": "1.0.0"},
            "last_scan_day": 0,
        }
    }
    rels = {"liba": ["1.0.0", "1.1.0"]}
    advs = {
        "A1": {
            "advisory_id": "A1",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 95,
            "likelihood": 500,
            "published_day": 0,
            "exploited_day": None,
        }
    }
    exps = [
        {
            "deployment_id": "d1",
            "advisory_id": "A1",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        }
    ]
    assert fn(0, 0, deps, rels, advs, exps, None) == []
    assert fn(0, 5, deps, rels, {}, [], None) == [] or len(fn(0, 5, deps, rels, {}, [], None)) <= 5
    # Out-of-window day returns empty even with slots > 0
    assert fn(1, 5, deps, rels, advs, exps, None) == []


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_inputs_not_mutated_and_numeric_semver_order(fn):
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 4,
            "windows": [2],
            "packages": {"libz": "1.9.0"},
            "last_scan_day": 0,
        }
    }
    # Deliberately provide unsorted releases and multi-digit minor version 1.10.0 > 1.9.0
    rels = {"libz": ["1.10.0", "1.2.0", "1.9.0"]}
    advs = {
        "A1": {
            "advisory_id": "A1",
            "package": "libz",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.10.0"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        }
    }
    exps = [
        {
            "deployment_id": "d1",
            "advisory_id": "A1",
            "package": "libz",
            "version": "1.9.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        }
    ]
    history = {"past_plan_slots": [(0, 10), (1, 10)]}
    snap = copy.deepcopy((deps, rels, advs, exps, history))

    out1 = fn(2, 1, deps, rels, advs, exps, history)
    out2 = fn(2, 1, deps, rels, advs, exps, history)

    assert out1 == out2
    assert (deps, rels, advs, exps, history) == snap
    assert out1 == [{"deployment_id": "d1", "package": "libz", "version": "1.10.0"}]
    _assert_plan_invariants(out1, 2, 1, deps, rels, advs, exps)


# ---------------------------------------------------------------------------
# Stale-overdue and stale-exploited guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_stale_overdue_and_exploited_flags_ignored(fn):
    # Both deployments daily; d_overdue has lower base (2*80=160) vs d_fresh (3*80=240),
    # BUT on day=11, d_overdue has fix_by=10 (day > fix_by -> 5x = 800 > 240!),
    # even though open_exposures carries a STALE overdue=False bool!
    deps = {
        "d_fresh": {
            "deployment_id": "d_fresh",
            "team_id": "t1",
            "criticality": 3,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {"liba": "1.0.0"},
            "last_scan_day": 0,
        },
        "d_overdue": {
            "deployment_id": "d_overdue",
            "team_id": "t1",
            "criticality": 2,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {"libb": "1.0.0"},
            "last_scan_day": 0,
        },
    }
    rels = {"liba": ["1.0.0", "1.1.0"], "libb": ["1.0.0", "1.1.0"]}
    advs = {
        "A_fresh": {
            "advisory_id": "A_fresh",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 0,
            "published_day": 10,
            "exploited_day": None,
        },
        "A_overdue": {
            "advisory_id": "A_overdue",
            "package": "libb",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 0,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d_fresh",
            "advisory_id": "A_fresh",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 10,
            "fix_by": 40,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d_overdue",
            "advisory_id": "A_overdue",
            "package": "libb",
            "version": "1.0.0",
            "opened_day": 3,
            "fix_by": 10,  # day=11 > 10 => actually OVERDUE!
            "exploited": False,
            "overdue": False,  # deliberately stale!
        },
    ]
    out = fn(11, 1, deps, rels, advs, exps, {"past_plan_slots": [(d, 1) for d in range(11)]})
    assert len(out) == 1
    assert out[0]["deployment_id"] == "d_overdue"
    _assert_plan_invariants(out, 11, 1, deps, rels, advs, exps)

    # Now test stale exploited=False when advisory has exploited_day <= day
    advs["A_fresh"]["exploited_day"] = 11  # 3 * 80 * 10 = 2400 > 800
    out2 = fn(11, 1, deps, rels, advs, exps, {"past_plan_slots": [(d, 1) for d in range(11)]})
    assert len(out2) == 1
    assert out2[0]["deployment_id"] == "d_fresh"


# ---------------------------------------------------------------------------
# Net-safe version selection: bundling & trap avoidance & Rule 4 safety
# ---------------------------------------------------------------------------


def test_build_plan_bundles_advisories_and_avoids_unfixed_trap():
    deps = {
        "d_bundle": {
            "deployment_id": "d_bundle",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {"libm": "1.0.0"},
            "last_scan_day": 0,
        },
        "d_trap": {
            "deployment_id": "d_trap",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {"libt": "1.0.0"},
            "last_scan_day": 0,
        },
    }
    rels = {
        "libm": ["1.0.0", "1.2.0", "1.5.0"],
        "libt": ["1.0.0", "1.2.0", "1.3.0"],  # 1.4.0 not released yet!
    }
    advs = {
        "A1": {
            "advisory_id": "A1",
            "package": "libm",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
            "severity": 90,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        "A2": {
            "advisory_id": "A2",
            "package": "libm",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.5.0"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        "T1": {
            "advisory_id": "T1",
            "package": "libt",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
            "severity": 75,
            "likelihood": 50,
            "published_day": 0,
            "exploited_day": None,
        },
        "T2_unfixed": {
            "advisory_id": "T2_unfixed",
            "package": "libt",
            "ranges": [{"introduced": "1.3.0", "fixed": "1.4.0"}],
            "severity": 99,
            "likelihood": 800,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d_bundle",
            "advisory_id": "A1",
            "package": "libm",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d_bundle",
            "advisory_id": "A2",
            "package": "libm",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d_trap",
            "advisory_id": "T1",
            "package": "libt",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        },
    ]

    out = planner.build_plan(0, 5, deps, rels, advs, exps, None)
    by_dep = {u["deployment_id"]: u["version"] for u in out}
    # Must jump straight to 1.5.0 to close BOTH A1 and A2
    assert by_dep["d_bundle"] == "1.5.0"
    # Must stop at 1.2.0 (closing T1 without opening T2_unfixed at 1.3.0!)
    assert by_dep["d_trap"] == "1.2.0"
    _assert_plan_invariants(out, 0, 5, deps, rels, advs, exps)


def test_rule4_enforced_even_when_only_closer_opens_worse_advisory():
    # Even if closing A_low via 1.1.0 opens A_high, Rule 4 requires using the slot when len < slots
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {"libx": "1.0.0"},
            "last_scan_day": 0,
        }
    }
    rels = {"libx": ["1.0.0", "1.1.0"]}
    advs = {
        "A_low": {
            "advisory_id": "A_low",
            "package": "libx",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 10,
            "likelihood": 0,
            "published_day": 0,
            "exploited_day": None,
        },
        "A_high": {
            "advisory_id": "A_high",
            "package": "libx",
            "ranges": [{"introduced": "1.1.0", "fixed": "1.2.0"}],
            "severity": 99,
            "likelihood": 900,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d1",
            "advisory_id": "A_low",
            "package": "libx",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 180,
            "exploited": False,
            "overdue": False,
        }
    ]
    out = planner.build_plan(0, 2, deps, rels, advs, exps, None)
    assert out == [{"deployment_id": "d1", "package": "libx", "version": "1.1.0"}]
    _assert_plan_invariants(out, 0, 2, deps, rels, advs, exps)


# ---------------------------------------------------------------------------
# Adversarial Weekend Bottleneck Counterexample
# ---------------------------------------------------------------------------


def test_adversarial_weekend_bottleneck_counterexample():
    """Verify build_plan avoids the myopic H1 trap (2,700) and achieves Optimal (1,980)."""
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
    past_slots = [(0, 1), (1, 1), (2, 1), (3, 1), (5, 1), (6, 1)]
    running = {d: dict(row["packages"]) for d, row in deployments.items()}

    total_loss = 0
    day4_picked: list[str] = []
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
        upgrades = planner.build_plan(
            d, s, deps_snap, releases, advisories, open_exps, {"past_plan_slots": list(past_slots)}
        )
        _assert_plan_invariants(upgrades, d, s, deps_snap, releases, advisories, open_exps)
        if d == 4:
            day4_picked = sorted(u["deployment_id"] for u in upgrades)
        for u in upgrades:
            running[u["deployment_id"]][u["package"]] = u["version"]
        for did, pkgs in running.items():
            if pkgs["libx"] == "1.0.0":
                total_loss += deployments[did]["criticality"] * 90 * (5 if d > 11 else 1)

    assert "d_weekly" not in day4_picked, f"Fell into myopic H1 trap on day 4: {day4_picked}"
    assert len(day4_picked) == 2
    assert total_loss == 1980, f"Expected optimal 1980, got {total_loss}"


# ---------------------------------------------------------------------------
# Full World simulator audit + max-scale latency test
# ---------------------------------------------------------------------------


def test_full_world_audit_and_beats_control():
    """Run build_plan through official world_1.World + world_1.audit and verify beats Control."""
    bench_dir = REPO_ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_planner  # type: ignore

    q = world_1.make_quarter(777, deployments=120, teams=6, packages=40, advisories=200, days=60)
    ctrl_loss, _ = bench_planner.run_quarter(q, planner.baseline_starting_policy)
    prod_loss, times = bench_planner.run_quarter(q, planner.build_plan)

    assert prod_loss < ctrl_loss, f"Expected prod_loss ({prod_loss}) < ctrl_loss ({ctrl_loss})"
    assert max(times) < 100.0, f"Slow plan call: {max(times):.1f} ms"


def test_max_scale_latency_ceiling():
    """Verify build_plan stays well under 100 ms per call at world_1.largest() scale."""
    # 300 deployments, 100 packages, 3,000 releases (30/pkg), 600 advisories, 30 pkgs/dep
    releases = {f"lib{p:03d}": [f"1.{v}.0" for v in range(30)] for p in range(100)}
    deployments = {}
    for i in range(300):
        win = [i % 7] if i % 3 == 0 else ([i % 7, (i + 3) % 7] if i % 3 == 1 else list(range(7)))
        pkgs = {f"lib{(i + k) % 100:03d}": f"1.{(i + k) % 25}.0" for k in range(30)}
        deployments[f"d{i:03d}"] = {
            "deployment_id": f"d{i:03d}",
            "team_id": f"t{i % 20:02d}",
            "criticality": (i % 5) + 1,
            "windows": win,
            "packages": pkgs,
            "last_scan_day": 50,
        }
    advisories = {}
    for a in range(600):
        pkg = f"lib{a % 100:03d}"
        intro = a % 20
        fixed = min(29, intro + 3 + (a % 5))
        advisories[f"ADV-{a:04d}"] = {
            "advisory_id": f"ADV-{a:04d}",
            "package": pkg,
            "ranges": [{"introduced": f"1.{intro}.0", "fixed": f"1.{fixed}.0"}],
            "severity": 30 + (a % 70),
            "likelihood": (a * 37) % 900,
            "published_day": a % 50,
            "exploited_day": (a % 50) + 2 if a % 20 == 0 else None,
        }

    open_exposures = []
    for dep_id, dep in deployments.items():
        for pkg, ver in dep["packages"].items():
            p_idx = int(pkg[3:])
            for k in range(6):
                aid = f"ADV-{k * 100 + p_idx:04d}"
                adv = advisories[aid]
                if world_1.inside(ver, adv["ranges"]):
                    open_exposures.append(
                        {
                            "deployment_id": dep_id,
                            "advisory_id": aid,
                            "package": pkg,
                            "version": ver,
                            "opened_day": adv["published_day"],
                            "fix_by": world_1.fix_by(adv["published_day"], adv["severity"]),
                            "exploited": adv["exploited_day"] is not None,
                            "overdue": False,
                        }
                    )

    history = {"past_plan_slots": [(d, 36 if d % 7 < 5 else 12) for d in range(50)]}

    # Warm up lru_cache once, then measure 5 consecutive calls
    _ = planner.build_plan(50, 36, deployments, releases, advisories, open_exposures, history)
    latencies_ms = []
    for day in range(51, 56):
        t0 = time.perf_counter()
        upgrades = planner.build_plan(day, 36, deployments, releases, advisories, open_exposures, history)
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        _assert_plan_invariants(upgrades, day, 36, deployments, releases, advisories, open_exposures)

    assert max(latencies_ms) < 100.0, f"Exceeded 100 ms ceiling at max scale: {latencies_ms}"


def test_preventive_safety_and_no_newly_opened_advisories():
    """Preventive upgrades on surplus slots must never open any known advisory or touch out-of-window deps."""
    deps = {
        "d_in_safe": {
            "deployment_id": "d_in_safe",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {"libsafe": "1.2.0", "libtrap": "1.0.0"},
            "last_scan_day": 0,
        },
        "d_out": {
            "deployment_id": "d_out",
            "team_id": "t1",
            "criticality": 5,
            "windows": [3],
            "packages": {"libsafe": "1.2.0"},
            "last_scan_day": 0,
        },
    }
    rels = {
        "libsafe": ["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0"],
        "libtrap": ["1.0.0", "1.1.0"],
    }
    advs = {
        "ADV_TRAP": {
            "advisory_id": "ADV_TRAP",
            "package": "libtrap",
            "ranges": [{"introduced": "1.1.0", "fixed": "1.2.0"}],  # 1.1.0 vulnerable, 1.2.0 unreleased!
            "severity": 90,
            "likelihood": 500,
            "published_day": 0,
            "exploited_day": None,
        }
    }
    out = planner.build_plan(0, 10, deps, rels, advs, [], None)
    _assert_plan_invariants(out, 0, 10, deps, rels, advs, [])
    # Must NOT upgrade libtrap (1.1.0 would open ADV_TRAP), must NOT touch d_out
    for u in out:
        assert u["deployment_id"] != "d_out"
        assert u["package"] != "libtrap"
        # Check no known advisory covers target version
        for adv in advs.values():
            if adv["package"] == u["package"]:
                assert not world_1.inside(u["version"], adv["ranges"])
    # Should preventively upgrade libsafe to newest safe release 1.4.0
    assert out == [{"deployment_id": "d_in_safe", "package": "libsafe", "version": "1.4.0"}]


def test_determinism_under_input_reordering_and_cold_start_history():
    """Output must be 100% deterministic across dict insertion orders and empty/None history."""
    deps = {
        f"d{i}": {
            "deployment_id": f"d{i}",
            "team_id": "t1",
            "criticality": (i % 5) + 1,
            "windows": [0, 3] if i % 2 == 0 else [0],
            "packages": {"liba": "1.0.0"},
            "last_scan_day": 0,
        }
        for i in range(6)
    }
    rels = {"liba": ["1.0.0", "1.1.0", "1.2.0"]}
    advs = {
        "A1": {
            "advisory_id": "A1",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        }
    }
    exps = [
        {
            "deployment_id": f"d{i}",
            "advisory_id": "A1",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        }
        for i in range(6)
    ]

    out_none = planner.build_plan(0, 3, deps, rels, advs, exps, None)
    out_empty_dict = planner.build_plan(0, 3, deps, rels, advs, exps, {})
    out_empty_list = planner.build_plan(0, 3, deps, rels, advs, exps, {"past_plan_slots": []})
    assert out_none == out_empty_dict == out_empty_list

    # Reverse dict & list orders
    deps_rev = dict(reversed(list(deps.items())))
    exps_rev = list(reversed(exps))
    out_rev = planner.build_plan(0, 3, deps_rev, rels, advs, exps_rev, None)
    assert out_rev == out_none


def test_future_exploited_day_not_counted_today():
    """An advisory with exploited_day > day must NOT be treated as already exploited on `day`."""
    deps = {
        "d_future_exp": {
            "deployment_id": "d_future_exp",
            "team_id": "t1",
            "criticality": 2,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {"liba": "1.0.0"},
            "last_scan_day": 0,
        },
        "d_higher_sev": {
            "deployment_id": "d_higher_sev",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {"libb": "1.0.0"},
            "last_scan_day": 0,
        },
    }
    rels = {"liba": ["1.0.0", "1.1.0"], "libb": ["1.0.0", "1.1.0"]}
    advs = {
        "A_future": {
            "advisory_id": "A_future",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 50,
            "likelihood": 0,
            "published_day": 0,
            "exploited_day": 10,  # future relative to day=2!
        },
        "A_high": {
            "advisory_id": "A_high",
            "package": "libb",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 0,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d_future_exp",
            "advisory_id": "A_future",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 90,
            "exploited": True,  # stale/wrong flag
            "overdue": False,
        },
        {
            "deployment_id": "d_higher_sev",
            "advisory_id": "A_high",
            "package": "libb",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        },
    ]
    for fn in (planner.baseline_starting_policy, planner.build_plan):
        out = fn(2, 1, deps, rels, advs, exps, None)
        assert len(out) == 1
        assert out[0]["deployment_id"] == "d_higher_sev"


def test_exact_ssp_matches_bruteforce_minimum():
    """Verify Reverse-Pull SSP achieves the exact global minimum against brute-force enumeration."""
    import itertools

    horizon = 3
    caps = [2, 1, 1]
    job_opts = [
        (900, [(0, 0), (1, 200), (2, 450)]),
        (800, [(0, 0), (1, 300), (2, 600)]),
        (650, [(0, 0)]),
        (700, [(1, 100), (2, 350)]),
        (500, [(0, 0), (2, 150)]),
    ]
    assign = planner._solve_exact_assignment(job_opts, caps, horizon)

    def eval_assign(a: list[int]) -> int:
        tot = 0
        for j, t in enumerate(a):
            ch, opts = job_opts[j]
            c = ch
            for ot, oc in opts:
                if ot == t:
                    c = oc
                    break
            tot += c
        return tot

    # Verify capacity feasibility
    for t in range(horizon):
        assert sum(1 for x in assign if x == t) <= caps[t]

    ssp_cost = eval_assign(assign)

    # Brute force all feasible assignments
    choices = [[t for t, _ in opts] + [horizon] for _ch, opts in job_opts]
    best_bf = 10**18
    for comb in itertools.product(*choices):
        if all(sum(1 for x in comb if x == t) <= caps[t] for t in range(horizon)):
            best_bf = min(best_bf, eval_assign(list(comb)))

    assert ssp_cost == best_bf, f"SSP cost {ssp_cost} != brute-force optimum {best_bf}"

