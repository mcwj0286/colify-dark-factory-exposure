"""Exhaustive unit, property, invariant, and max-scale latency tests for Stage 2 planner."""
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
import world_2  # type: ignore  # noqa: E402


def _plan_cost(upgrades: list[dict[str, str]]) -> int:
    grouped = {
        (u["ecosystem"], u["package"], world_2.order(u["ecosystem"], u["version"]))
        for u in upgrades
        if u["ecosystem"] != "plain"
    }
    return len(grouped) + sum(u["ecosystem"] == "plain" for u in upgrades)


def _assert_stage2_invariants(
    upgrades: list[dict[str, str]],
    day: int,
    slots: int,
    deployments: dict[str, dict[str, Any]],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict[str, Any]],
    open_exposures: list[dict[str, Any]],
) -> None:
    """Assert Stage 2 Rules 3 & 4, exact output contract, yank/freeze exclusion, shared slots."""
    assert isinstance(upgrades, list)
    dow = day % 7
    seen_triples: set[tuple[str, str, str]] = set()
    rel_sets = {k: set(vs) for k, vs in releases.items()}

    for u in upgrades:
        assert set(u.keys()) == {"deployment_id", "ecosystem", "package", "version"}
        dep_id, eco, pkg, target = u["deployment_id"], u["ecosystem"], u["package"], u["version"]
        assert dep_id in deployments
        dep = deployments[dep_id]
        assert dow in dep["windows"], f"{dep_id} outside window on day {day}"
        assert not any(f <= day <= until for f, until in dep.get("freezes", ())), (
            f"{dep_id} is frozen on day {day}"
        )
        key = (eco, pkg)
        assert key in dep["packages"], f"{dep_id} does not run {key}"
        running = dep["packages"][key]
        # Must be exact released string from non-yanked releases
        assert target in rel_sets.get(key, set()), f"{key} {target!r} not in non-yanked releases"
        # Must be strictly newer in ecosystem order (rejects equivalent spellings!)
        assert world_2.order(eco, target) > world_2.order(eco, running), (
            f"{key} {target!r} not strictly newer than {running!r}"
        )
        triple = (dep_id, eco, pkg)
        assert triple not in seen_triples, f"Duplicate upgrade for {triple}"
        seen_triples.add(triple)

    cost = _plan_cost(upgrades)
    assert cost <= slots, f"Shared-slot cost {cost} exceeds slots {slots}"

    # Rule 4: if cost < slots, no remaining eligible open exposure may be closable
    if cost < slots:
        for exp in open_exposures:
            dep_id, eco, pkg = exp["deployment_id"], exp["ecosystem"], exp["package"]
            if (dep_id, eco, pkg) in seen_triples:
                continue
            dep = deployments[dep_id]
            if dow not in dep["windows"]:
                continue
            if any(f <= day <= until for f, until in dep.get("freezes", ())):
                continue
            key = (eco, pkg)
            running = dep["packages"][key]
            adv = advisories[exp["advisory_id"]]
            closers = [
                v
                for v in releases.get(key, [])
                if world_2.order(eco, v) > world_2.order(eco, running)
                and not world_2.inside(eco, v, adv["ranges"])
            ]
            assert not closers, (
                f"Rule 4 violated: cost {cost} < {slots} while ({dep_id}, {key}) has "
                f"closable exposure {exp['advisory_id']} via {closers[0]}"
            )


# ---------------------------------------------------------------------------
# 1. Exhaustive 4-Ecosystem Version Order, Equivalence & Validation Tests
# ---------------------------------------------------------------------------


def test_version_order_plain_wren_heron_crane_chains():
    # plain
    plain_chain = ["0.0.0", "0.0.1", "0.1.0", "1.0.0", "1.2.0", "1.9.0", "1.10.0", "2.0.0"]
    for a, b in zip(plain_chain, plain_chain[1:]):
        assert planner.order("plain", a) < planner.order("plain", b)
        assert planner.order("plain", a) == world_2.order("plain", a)

    # wren: alphanumeric < numeric pre-release < release; build ignored
    wren_chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.alpha",
        "1.0.0-alpha.beta",
        "1.0.0-alpha.1",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0-1",
        "1.0.0-2",
        "1.0.0-10",
        "1.0.0",
        "1.0.1-alpha",
    ]
    for a, b in zip(wren_chain, wren_chain[1:]):
        assert planner.order("wren", a) < planner.order("wren", b), f"{a} not < {b}"
        assert planner.order("wren", a) == world_2.order("wren", a)
    # Build metadata equivalence
    assert planner.order("wren", "1.0.0") == planner.order("wren", "1.0.0+build.1")
    assert planner.order("wren", "1.0.0-rc.1+a") == planner.order("wren", "1.0.0-rc.1+b.99")

    # heron: .dev < a < b < rc < none < .post; trailing zeros equal; epoch wins
    heron_chain = [
        "0.9.9",
        "2.0.dev0",
        "2.0.dev1",
        "2.0a0",
        "2.0a1",
        "2.0b0",
        "2.0rc0",
        "2.0rc1",
        "2.0",
        "2.0.post0",
        "2.0.post3",
        "2.0.1",
        "1!0.1.dev0",
        "1!0.1",
    ]
    for a, b in zip(heron_chain, heron_chain[1:]):
        assert planner.order("heron", a) < planner.order("heron", b), f"{a} not < {b}"
        assert planner.order("heron", a) == world_2.order("heron", a)
    # Trailing zeros & epoch 0 equivalence
    assert planner.order("heron", "2.0") == planner.order("heron", "2.0.0")
    assert planner.order("heron", "2.0") == planner.order("heron", "2.0.0.0.0")
    assert planner.order("heron", "2.0") == planner.order("heron", "0!2.0.0")
    assert planner.order("heron", "2.0rc1") == planner.order("heron", "0!2.0.0rc1")

    # crane: ~ < end-of-run < A-Z < a-z < . < +; default revision 0; leading zeros equal
    crane_chain = [
        "1.0~~",
        "1.0~~a",
        "1.0~",
        "1.0~rc1-1",
        "1.0~rc2-1",
        "1.0",
        "1.0-1",
        "1.0-2",
        "1.0-10",
        "1.0A-1",
        "1.0Z-1",
        "1.0a-1",
        "1.0z-1",
        "1.0.a-1",
        "1.0+a-1",
        "1.0+dfsg1-1",
        "1.1-1",
        "1.10-1",
        "1:0.1~rc1-1",
    ]
    for a, b in zip(crane_chain, crane_chain[1:]):
        assert planner.order("crane", a) < planner.order("crane", b), f"{a} not < {b}"
        assert planner.order("crane", a) == world_2.order("crane", a)
    # Crane equivalence: default epoch 0, default revision 0, leading zeros in digit runs
    assert planner.order("crane", "1.2") == planner.order("crane", "1.2-0")
    assert planner.order("crane", "1.2") == planner.order("crane", "0:1.2")
    assert planner.order("crane", "1.2") == planner.order("crane", "0:1.2-0")
    assert planner.order("crane", "01.002-003") == planner.order("crane", "1.2-3")


def test_version_validation_matches_world2_on_invalid_inputs():
    invalid_cases = [
        ("unknown", "1.0.0"),
        ("plain", "01.0.0"),
        ("plain", "1.2"),
        ("plain", "1.2.3.4"),
        ("plain", "1.1000000000.0"),
        ("wren", "1.0.0-01"),
        ("wren", "1.0.0-"),
        ("wren", "1.0.0+"),
        ("wren", "1.0.0-" + "a" * 60),
        ("heron", "1.2.3.4.5.6"),
        ("heron", "2.0a1.post1"),
        ("heron", "2.0.rc1"),
        ("heron", "01!1.0"),
        ("crane", "a1.0"),
        ("crane", "1.1234567890-1"),
        ("crane", "1.0-"),
        ("crane", "1.0_1"),
        ("crane", "1." + "0" * 63),
    ]
    for eco, text in invalid_cases:
        with pytest.raises(ValueError):
            world_2.order(eco, text)
        with pytest.raises(ValueError):
            planner.order(eco, text)


def test_version_order_property_equivalence_against_world2_generated_quarter():
    q = world_2.make_quarter(555, deployments=80, teams=4, packages=40, advisories=120, days=30)
    seen = 0
    for day_ev in q["days"]:
        for rel in day_ev["releases"]:
            eco, v = rel["ecosystem"], rel["version"]
            assert planner.order(eco, v) == world_2.order(eco, v)
            seen += 1
        for adv in day_ev["advisories"]:
            eco = adv["ecosystem"]
            for rng in adv["ranges"]:
                for bound in ("introduced", "fixed"):
                    if rng[bound] is not None:
                        assert planner.order(eco, rng[bound]) == world_2.order(eco, rng[bound])
                        seen += 1
    assert seen > 500


# ---------------------------------------------------------------------------
# 2. Ecosystem Isolation, Equivalent Spellings, Yank & Freeze Exclusions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_same_package_name_different_ecosystems_and_equivalent_spellings(fn):
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {
                ("heron", "libz"): "2.0.0",        # equivalent to released "2.0" — must NOT upgrade to "2.0"!
                ("wren", "libz"): "1.0.0+build.9", # equivalent to released "1.0.0" — must NOT upgrade to "1.0.0"!
                ("crane", "libz"): "0:1.2-0",      # equivalent to released "1.2" — must NOT upgrade to "1.2"!
            },
            "last_scan_day": 0,
            "freezes": [],
        }
    }
    rels = {
        ("heron", "libz"): ["1.0", "2.0", "2.1"],
        ("wren", "libz"): ["1.0.0", "1.0.1"],
        ("crane", "libz"): ["1.2", "1.3-1"],
    }
    advs = {
        "A_H": {
            "advisory_id": "A_H",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "2.1"}],
            "severity": 90,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        "A_W": {
            "advisory_id": "A_W",
            "ecosystem": "wren",
            "package": "libz",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.0.1"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        "A_C": {
            "advisory_id": "A_C",
            "ecosystem": "crane",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "1.3-1"}],
            "severity": 70,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d1",
            "advisory_id": "A_H",
            "ecosystem": "heron",
            "package": "libz",
            "version": "2.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d1",
            "advisory_id": "A_W",
            "ecosystem": "wren",
            "package": "libz",
            "version": "1.0.0+build.9",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d1",
            "advisory_id": "A_C",
            "ecosystem": "crane",
            "package": "libz",
            "version": "0:1.2-0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        },
    ]

    # With slots=2, must pick at most 2 distinct ecosystem/package upgrades (never share across ecosystems!)
    out2 = fn(0, 2, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out2, 0, 2, deps, rels, advs, exps)
    assert _plan_cost(out2) == 2

    # With slots=3, closes all three with exact strictly newer released strings
    out3 = fn(0, 3, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out3, 0, 3, deps, rels, advs, exps)
    by_eco = {u["ecosystem"]: u["version"] for u in out3}
    assert by_eco == {"heron": "2.1", "wren": "1.0.1", "crane": "1.3-1"}


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_yank_exclusion_and_yanked_running_version(fn):
    deps = {
        "d_yanked_run": {
            "deployment_id": "d_yanked_run",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("heron", "liba"): "1.5"},  # 1.5 was yanked so NOT in releases!
            "last_scan_day": 0,
            "freezes": [],
        },
        "d_only_yanked_fix": {
            "deployment_id": "d_only_yanked_fix",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("wren", "libb"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
    }
    # Non-yanked releases only: 1.5 yanked from liba, 1.1.0 yanked from libb
    rels = {
        ("heron", "liba"): ["1.0", "1.6"],
        ("wren", "libb"): ["1.0.0"],
    }
    advs = {
        "A1": {
            "advisory_id": "A1",
            "ecosystem": "heron",
            "package": "liba",
            "ranges": [{"introduced": "1.0", "fixed": "1.6"}],
            "severity": 90,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        "A2": {
            "advisory_id": "A2",
            "ecosystem": "wren",
            "package": "libb",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 99,
            "likelihood": 900,
            "published_day": 0,
            "exploited_day": 0,
        },
    }
    exps = [
        {
            "deployment_id": "d_yanked_run",
            "advisory_id": "A1",
            "ecosystem": "heron",
            "package": "liba",
            "version": "1.5",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d_only_yanked_fix",
            "advisory_id": "A2",
            "ecosystem": "wren",
            "package": "libb",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": True,
            "overdue": False,
        },
    ]
    history = {"yanked_releases": {("heron", "liba"): ["1.5"], ("wren", "libb"): ["1.1.0"]}}
    out = fn(0, 5, deps, rels, advs, exps, history)
    _assert_stage2_invariants(out, 0, 5, deps, rels, advs, exps)
    assert out == [{"deployment_id": "d_yanked_run", "ecosystem": "heron", "package": "liba", "version": "1.6"}]


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_freeze_inclusive_boundaries_and_exclusion(fn):
    deps = {
        "d_frozen": {
            "deployment_id": "d_frozen",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("plain", "liba"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [(5, 8)],
        }
    }
    rels = {("plain", "liba"): ["1.0.0", "1.1.0"]}
    advs = {
        "A1": {
            "advisory_id": "A1",
            "ecosystem": "plain",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 99,
            "likelihood": 900,
            "published_day": 0,
            "exploited_day": 0,
        }
    }
    exps = [
        {
            "deployment_id": "d_frozen",
            "advisory_id": "A1",
            "ecosystem": "plain",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": True,
            "overdue": False,
        }
    ]
    # Day 4 (before freeze): MUST upgrade
    assert len(fn(4, 2, deps, rels, advs, exps, None)) == 1
    # Days 5, 6, 7, 8 (inclusive freeze): MUST return empty!
    for d in (5, 6, 7, 8):
        out = fn(d, 2, deps, rels, advs, exps, None)
        assert out == [], f"Upgraded frozen deployment on day {d}: {out}"
        _assert_stage2_invariants(out, d, 2, deps, rels, advs, exps)
    # Day 9 (after freeze): MUST upgrade
    assert len(fn(9, 2, deps, rels, advs, exps, None)) == 1


def test_build_plan_freeze_preemption_prioritizes_entering_freeze():
    """Between two identical daily deployments, build_plan must prioritize the one freezing tomorrow."""
    deps = {
        "d_free": {
            "deployment_id": "d_free",
            "team_id": "t1",
            "criticality": 4,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("plain", "liba"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
        "d_freezing": {
            "deployment_id": "d_freezing",
            "team_id": "t1",
            "criticality": 4,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("plain", "libb"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [(3, 12)],  # 10-day freeze starting tomorrow (day 3)!
        },
    }
    rels = {
        ("plain", "liba"): ["1.0.0", "1.1.0"],
        ("plain", "libb"): ["1.0.0", "1.1.0"],
    }
    advs = {
        "A1": {
            "advisory_id": "A1",
            "ecosystem": "plain",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 2,
            "exploited_day": None,
        },
        "A2": {
            "advisory_id": "A2",
            "ecosystem": "plain",
            "package": "libb",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 100,
            "published_day": 2,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d_free",
            "advisory_id": "A1",
            "ecosystem": "plain",
            "package": "liba",
            "version": "1.0.0",
            "opened_day": 2,
            "fix_by": 32,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d_freezing",
            "advisory_id": "A2",
            "ecosystem": "plain",
            "package": "libb",
            "version": "1.0.0",
            "opened_day": 2,
            "fix_by": 32,
            "exploited": False,
            "overdue": False,
        },
    ]
    out = planner.build_plan(2, 1, deps, rels, advs, exps, {"past_plan_slots": [(0, 1), (1, 1)]})
    _assert_stage2_invariants(out, 2, 1, deps, rels, advs, exps)
    assert len(out) == 1
    assert out[0]["deployment_id"] == "d_freezing"


# ---------------------------------------------------------------------------
# 3. Shared-Slot Accounting, Control Walk-to-End & 0-Slot Piggybacking
# ---------------------------------------------------------------------------


def test_control_shared_slot_walk_to_end_and_reuse_opened_bundle():
    """Spec 'A starting policy': walk continues past full slots to add exposures sharing an opened slot,
    and picks oldest closer that fits within `slots` (even if an older closer would need a new slot)."""
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("heron", "libz"): "1.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
        "d2": {
            "deployment_id": "d2",
            "team_id": "t1",
            "criticality": 4,
            "windows": [0],
            "packages": {("plain", "libp"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
        "d3": {
            "deployment_id": "d3",
            "team_id": "t1",
            "criticality": 1,
            "windows": [0],
            "packages": {("heron", "libz"): "1.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
    }
    rels = {
        ("heron", "libz"): ["1.0", "2.0", "2.1"],
        ("plain", "libp"): ["1.0.0", "1.1.0"],
    }
    advs = {
        # d1 needs 2.1 (opens bundle (heron, libz, 2.1), taking 1 of 1 slots)
        "A1": {
            "advisory_id": "A1",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "2.1"}],
            "severity": 95,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        # d2 is plain (higher weight than d3, skipped because slots=1 already full!)
        "A2": {
            "advisory_id": "A2",
            "ecosystem": "plain",
            "package": "libp",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 90,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
        # d3 is closed by 2.0 OR 2.1; 2.0 would cost +1 (exceeds slots=1), 2.1 costs +0 (already open!)
        "A3": {
            "advisory_id": "A3",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "2.0"}],
            "severity": 50,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d1",
            "advisory_id": "A1",
            "ecosystem": "heron",
            "package": "libz",
            "version": "1.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d2",
            "advisory_id": "A2",
            "ecosystem": "plain",
            "package": "libp",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": False,
            "overdue": False,
        },
        {
            "deployment_id": "d3",
            "advisory_id": "A3",
            "ecosystem": "heron",
            "package": "libz",
            "version": "1.0",
            "opened_day": 0,
            "fix_by": 90,
            "exploited": False,
            "overdue": False,
        },
    ]
    out = planner.baseline_starting_policy(0, 1, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out, 0, 1, deps, rels, advs, exps)
    assert _plan_cost(out) == 1
    assert out == [
        {"deployment_id": "d1", "ecosystem": "heron", "package": "libz", "version": "2.1"},
        {"deployment_id": "d3", "ecosystem": "heron", "package": "libz", "version": "2.1"},
    ]


def test_build_plan_fleet_bundle_beats_single_plain_and_piggybacks_zero_slot():
    """With 1 slot, upgrading 5 exposed heron deployments for 1 slot beats 1 plain deployment."""
    deps: dict[str, dict[str, Any]] = {
        "d_plain": {
            "deployment_id": "d_plain",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("plain", "libp"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        }
    }
    exps = [
        {
            "deployment_id": "d_plain",
            "advisory_id": "A_P",
            "ecosystem": "plain",
            "package": "libp",
            "version": "1.0.0",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        }
    ]
    for i in range(5):
        did = f"d_h{i}"
        deps[did] = {
            "deployment_id": did,
            "team_id": "t1",
            "criticality": 3,
            "windows": [0],
            "packages": {("heron", "libh"): "1.0"},
            "last_scan_day": 0,
            "freezes": [],
        }
        exps.append(
            {
                "deployment_id": did,
                "advisory_id": "A_H",
                "ecosystem": "heron",
                "package": "libh",
                "version": "1.0",
                "opened_day": 0,
                "fix_by": 30,
                "exploited": False,
                "overdue": False,
            }
        )
    # Plus an unexposed peer that can piggyback for 0 extra slots!
    deps["d_peer"] = {
        "deployment_id": "d_peer",
        "team_id": "t1",
        "criticality": 5,
        "windows": [0],
        "packages": {("heron", "libh"): "1.0"},
        "last_scan_day": 0,
        "freezes": [],
    }
    rels = {
        ("plain", "libp"): ["1.0.0", "1.1.0"],
        ("heron", "libh"): ["0.8", "0.9", "1.0", "1.1", "1.2"],
    }
    advs = {
        "A_P": {
            "advisory_id": "A_P",
            "ecosystem": "plain",
            "package": "libp",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 50,
            "published_day": 0,
            "exploited_day": None,
        },
        "A_H": {
            "advisory_id": "A_H",
            "ecosystem": "heron",
            "package": "libh",
            "ranges": [{"introduced": "1.0", "fixed": "1.1"}],
            "severity": 80,
            "likelihood": 50,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    out = planner.build_plan(0, 1, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out, 0, 1, deps, rels, advs, exps)
    assert _plan_cost(out) == 1
    upgraded_ids = {u["deployment_id"] for u in out}
    # All 5 exposed heron deployments must be upgraded together in 1 slot (total weight 5*3*80=1200 >> 5*80=400)
    for i in range(5):
        assert f"d_h{i}" in upgraded_ids
    assert "d_plain" not in upgraded_ids


# ---------------------------------------------------------------------------
# 4. Stale Booleans, Rule 4 Edge Case, Determinism & Immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_stale_flags_and_immutability_and_determinism(fn):
    deps = {
        "d_fresh": {
            "deployment_id": "d_fresh",
            "team_id": "t1",
            "criticality": 3,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("plain", "liba"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
        "d_overdue": {
            "deployment_id": "d_overdue",
            "team_id": "t1",
            "criticality": 2,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("plain", "libb"): "1.0.0"},
            "last_scan_day": 0,
            "freezes": [],
        },
    }
    rels = {("plain", "liba"): ["1.0.0", "1.1.0"], ("plain", "libb"): ["1.0.0", "1.1.0"]}
    advs = {
        "A_fresh": {
            "advisory_id": "A_fresh",
            "ecosystem": "plain",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
            "severity": 80,
            "likelihood": 0,
            "published_day": 10,
            "exploited_day": None,
        },
        "A_overdue": {
            "advisory_id": "A_overdue",
            "ecosystem": "plain",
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
            "ecosystem": "plain",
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
            "ecosystem": "plain",
            "package": "libb",
            "version": "1.0.0",
            "opened_day": 3,
            "fix_by": 10,  # day=11 > 10 => actually OVERDUE despite stale overdue=False
            "exploited": False,
            "overdue": False,
        },
    ]
    history = {"past_plan_slots": [(d, 1) for d in range(11)], "yanked_releases": {}}
    snap = copy.deepcopy((deps, rels, advs, exps, history))
    out1 = fn(11, 1, deps, rels, advs, exps, history)
    out2 = fn(11, 1, dict(reversed(list(deps.items()))), rels, advs, list(reversed(exps)), history)
    assert out1 == out2
    assert (deps, rels, advs, exps, history) == snap
    assert len(out1) == 1 and out1[0]["deployment_id"] == "d_overdue"
    _assert_stage2_invariants(out1, 11, 1, deps, rels, advs, exps)

    # Future exploited_day > day must NOT count as exploited today
    advs["A_fresh"]["exploited_day"] = 15
    exps[0]["exploited"] = True  # stale wrong bool
    out3 = fn(11, 1, deps, rels, advs, exps, history)
    assert len(out3) == 1 and out3[0]["deployment_id"] == "d_overdue"


def test_rule4_enforced_when_only_closer_opens_worse_advisory():
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("crane", "libx"): "1.0-1"},
            "last_scan_day": 0,
            "freezes": [],
        }
    }
    rels = {("crane", "libx"): ["1.0-1", "1.1-1"]}
    advs = {
        "A_low": {
            "advisory_id": "A_low",
            "ecosystem": "crane",
            "package": "libx",
            "ranges": [{"introduced": "1.0-1", "fixed": "1.1-1"}],
            "severity": 10,
            "likelihood": 0,
            "published_day": 0,
            "exploited_day": None,
        },
        "A_high": {
            "advisory_id": "A_high",
            "ecosystem": "crane",
            "package": "libx",
            "ranges": [{"introduced": "1.1-1", "fixed": "1.2-1"}],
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
            "ecosystem": "crane",
            "package": "libx",
            "version": "1.0-1",
            "opened_day": 0,
            "fix_by": 180,
            "exploited": False,
            "overdue": False,
        }
    ]
    out = planner.build_plan(0, 2, deps, rels, advs, exps, None)
    assert out == [{"deployment_id": "d1", "ecosystem": "crane", "package": "libx", "version": "1.1-1"}]
    _assert_stage2_invariants(out, 0, 2, deps, rels, advs, exps)


def test_overlapping_freezes_and_zero_slot_piggyback_never_opens_known_advisory():
    """Overlapping freeze intervals exclude union of days; 0-slot piggyback never upgrades
    an unexposed deployment onto a version that has an active advisory."""
    deps = {
        "d_exposed": {
            "deployment_id": "d_exposed",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("heron", "libz"): "1.0"},
            "last_scan_day": 0,
            "freezes": [(2, 5), (4, 8), (12, 12)],
        },
        "d_unexposed": {
            "deployment_id": "d_unexposed",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0, 1, 2, 3, 4, 5, 6],
            "packages": {("heron", "libz"): "1.5"},
            "last_scan_day": 0,
            "freezes": [],
        },
    }
    # 2.0 fixes A_old ([1.0, 1.5))? No, A_old is [1.0, 1.2), and A_new is [2.0, 2.1) (2.1 unreleased!).
    # Only release > 1.0 is 2.0, so d_exposed moves to 2.0 via Rule 4 or net gain,
    # while d_unexposed at 1.5 has ZERO exposures and MUST NOT piggyback onto vulnerable 2.0!
    rels = {("heron", "libz"): ["1.0", "1.5", "2.0"]}
    advs = {
        "A_old": {
            "advisory_id": "A_old",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "1.0", "fixed": "1.2"}],
            "severity": 95,
            "likelihood": 900,
            "published_day": 0,
            "exploited_day": 0,
        },
        "A_new": {
            "advisory_id": "A_new",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "2.0", "fixed": "2.1"}],
            "severity": 50,
            "likelihood": 100,
            "published_day": 0,
            "exploited_day": None,
        },
    }
    exps = [
        {
            "deployment_id": "d_exposed",
            "advisory_id": "A_old",
            "ecosystem": "heron",
            "package": "libz",
            "version": "1.0",
            "opened_day": 0,
            "fix_by": 7,
            "exploited": True,
            "overdue": False,
        }
    ]
    # Overlapping freezes: d_exposed frozen on days 2..8 and 12
    for d in (2, 3, 4, 5, 6, 7, 8, 12):
        out_f = planner.build_plan(d, 5, deps, rels, advs, exps, None)
        assert all(u["deployment_id"] != "d_exposed" for u in out_f)
        _assert_stage2_invariants(out_f, d, 5, deps, rels, advs, exps)

    # On day 1 (eligible): d_exposed closes A_old (1.5 is safe, 2.0 has A_new -> must prefer 1.5!)
    out_d1 = planner.build_plan(1, 5, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out_d1, 1, 5, deps, rels, advs, exps)
    by_dep = {u["deployment_id"]: u["version"] for u in out_d1}
    assert by_dep.get("d_exposed") == "1.5"
    assert "d_unexposed" not in by_dep

    # Now remove 1.5 from releases (yanked!) so only 2.0 exists: d_exposed moves to 2.0,
    # and d_unexposed MUST NOT piggyback onto vulnerable 2.0!
    rels_yanked = {("heron", "libz"): ["1.0", "2.0"]}
    out_y = planner.build_plan(1, 5, deps, rels_yanked, advs, exps, None)
    _assert_stage2_invariants(out_y, 1, 5, deps, rels_yanked, advs, exps)
    by_dep_y = {u["deployment_id"]: u["version"] for u in out_y}
    assert by_dep_y.get("d_exposed") == "2.0"
    assert "d_unexposed" not in by_dep_y


@pytest.mark.parametrize("fn", [planner.baseline_starting_policy, planner.build_plan])
def test_zero_slots_empty_and_unsorted_releases(fn):
    deps = {
        "d1": {
            "deployment_id": "d1",
            "team_id": "t1",
            "criticality": 5,
            "windows": [0],
            "packages": {("wren", "liba"): "1.0.0-alpha"},
            "last_scan_day": 0,
            "freezes": [],
        }
    }
    # Deliberately unsorted releases in wren order: 1.0.0-1 < 1.0.0 < 1.1.0
    rels = {("wren", "liba"): ["1.1.0", "1.0.0", "1.0.0-1", "1.0.0-alpha"]}
    advs = {
        "A1": {
            "advisory_id": "A1",
            "ecosystem": "wren",
            "package": "liba",
            "ranges": [{"introduced": "1.0.0-alpha", "fixed": "1.0.0-1"}],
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
            "ecosystem": "wren",
            "package": "liba",
            "version": "1.0.0-alpha",
            "opened_day": 0,
            "fix_by": 30,
            "exploited": False,
            "overdue": False,
        }
    ]
    assert fn(0, 0, deps, rels, advs, exps, None) == []
    assert fn(1, 5, deps, rels, advs, exps, None) == []  # out of window
    out = fn(0, 1, deps, rels, advs, exps, None)
    _assert_stage2_invariants(out, 0, 1, deps, rels, advs, exps)
    assert len(out) == 1
    if fn is planner.baseline_starting_policy:
        # Control picks oldest closer: 1.0.0-1!
        assert out[0]["version"] == "1.0.0-1"


# ---------------------------------------------------------------------------
# 5. Official world_2.World + world_2.audit Integration & Max-Scale Latency
# ---------------------------------------------------------------------------


def test_official_world2_audit_and_beats_control():
    bench_dir = REPO_ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_planner  # type: ignore

    q = world_2.make_quarter(777, deployments=100, teams=6, packages=40, advisories=160, days=45)
    ctrl_loss, _ = bench_planner.run_quarter(q, planner.baseline_starting_policy, do_audit=True)
    prod_loss, times = bench_planner.run_quarter(q, planner.build_plan, do_audit=True)

    assert prod_loss < ctrl_loss, f"Expected prod_loss ({prod_loss}) < ctrl_loss ({ctrl_loss})"
    assert max(times) < 250.0, f"Max latency exceeded 250 ms: {max(times):.1f} ms"


def test_control_exact_equivalence_with_world2_reference():
    """Verify baseline_starting_policy matches an independent world_2-based reference on every day."""
    def world2_reference_control(
        day: int,
        slots: int,
        deployments: dict[str, dict[str, Any]],
        releases: dict[tuple[str, str], list[str]],
        advisories: dict[str, dict[str, Any]],
        open_exposures: list[dict[str, Any]],
        history: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        del history
        dow = day % 7
        ranked = []
        for e in open_exposures:
            dep = deployments[e["deployment_id"]]
            if dow not in dep["windows"] or any(f <= day <= u for f, u in dep.get("freezes", ())):
                continue
            adv = advisories[e["advisory_id"]]
            w = world_2.weight(dep["criticality"], adv["severity"], adv.get("exploited_day"), day, e["fix_by"])
            ranked.append((-w, e["deployment_id"], e["advisory_id"], e))
        ranked.sort(key=lambda x: (x[0], x[1], x[2]))
        upgrades: list[dict[str, str]] = []
        done: set[tuple[str, str, str]] = set()
        for _nw, dep_id, adv_id, e in ranked:
            eco, pkg = e["ecosystem"], e["package"]
            if (dep_id, eco, pkg) in done:
                continue
            dep = deployments[dep_id]
            running = dep["packages"][(eco, pkg)]
            adv = advisories[adv_id]
            rels = sorted(releases.get((eco, pkg), ()), key=lambda v: world_2.order(eco, v))
            for v in rels:
                if world_2.order(eco, v) > world_2.order(eco, running) and not world_2.inside(eco, v, adv["ranges"]):
                    cand = {"deployment_id": dep_id, "ecosystem": eco, "package": pkg, "version": v}
                    if _plan_cost(upgrades + [cand]) <= slots:
                        upgrades.append(cand)
                        done.add((dep_id, eco, pkg))
                        break
        return upgrades

    bench_dir = REPO_ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import bench_planner  # type: ignore

    q = world_2.make_quarter(888, deployments=60, teams=4, packages=30, advisories=90, days=25)
    loss_ctrl, _ = bench_planner.fast_run_quarter(q, planner.baseline_starting_policy)
    loss_ref, _ = bench_planner.fast_run_quarter(q, world2_reference_control)
    assert loss_ctrl == loss_ref, f"Control loss {loss_ctrl} != world_2 reference {loss_ref}"


def test_largest_scale_latency_ceiling():
    """Verify build_plan stays < 100ms p99 and < 250ms max at world_2.largest() scale."""
    ecos = ("plain", "wren", "heron", "crane")
    releases: dict[tuple[str, str], list[str]] = {}
    for p in range(100):
        eco = ecos[p % 4]
        pkg = f"lib{p:03d}"
        if eco == "plain":
            vers = [f"1.{v}.0" for v in range(30)]
        elif eco == "wren":
            vers = [f"1.{v}.0-rc.1" if v % 3 == 1 else f"1.{v}.0" for v in range(30)]
        elif eco == "heron":
            vers = [f"1.{v}" if v % 4 != 2 else f"1.{v}.post1" for v in range(30)]
        else:
            vers = [f"1.{v}-1" if v % 4 != 1 else f"1.{v}~rc1-1" for v in range(30)]
        vers.sort(key=lambda s, e=eco: world_2.order(e, s))
        releases[(eco, pkg)] = vers

    pkg_keys = list(releases.keys())
    deployments: dict[str, dict[str, Any]] = {}
    for i in range(300):
        win = [i % 7] if i % 3 == 0 else ([i % 7, (i + 3) % 7] if i % 3 == 1 else list(range(7)))
        pkgs = {}
        for k in range(30):
            pk = pkg_keys[(i + k) % 100]
            pkgs[pk] = releases[pk][(i + k) % 25]
        freezes = [(52, 58)] if i % 10 == 0 else []
        deployments[f"d{i:03d}"] = {
            "deployment_id": f"d{i:03d}",
            "team_id": f"t{i % 20:02d}",
            "criticality": (i % 5) + 1,
            "windows": win,
            "packages": pkgs,
            "last_scan_day": 50,
            "freezes": freezes,
        }

    advisories: dict[str, dict[str, Any]] = {}
    for a in range(600):
        eco, pkg = pkg_keys[a % 100]
        vers = releases[(eco, pkg)]
        intro = a % 20
        fixed = min(29, intro + 3 + (a % 5))
        advisories[f"ADV-{a:04d}"] = {
            "advisory_id": f"ADV-{a:04d}",
            "ecosystem": eco,
            "package": pkg,
            "ranges": [{"introduced": vers[intro], "fixed": vers[fixed]}],
            "severity": 30 + (a % 70),
            "likelihood": (a * 37) % 900,
            "published_day": a % 50,
            "exploited_day": (a % 50) + 2 if a % 20 == 0 else None,
        }

    open_exposures: list[dict[str, Any]] = []
    for dep_id, dep in deployments.items():
        for (eco, pkg), ver in dep["packages"].items():
            p_idx = int(pkg[3:])
            for k in range(6):
                aid = f"ADV-{k * 100 + p_idx:04d}"
                adv = advisories[aid]
                if world_2.inside(eco, ver, adv["ranges"]):
                    open_exposures.append(
                        {
                            "deployment_id": dep_id,
                            "advisory_id": aid,
                            "ecosystem": eco,
                            "package": pkg,
                            "version": ver,
                            "opened_day": adv["published_day"],
                            "fix_by": world_2.fix_by(adv["published_day"], adv["severity"]),
                            "exploited": adv["exploited_day"] is not None,
                            "overdue": False,
                        }
                    )

    history = {"past_plan_slots": [(d, 18 if d % 7 < 5 else 6) for d in range(50)], "yanked_releases": {}}

    # Warm up version parser cache once, then measure 10 consecutive days
    _ = planner.build_plan(50, 18, deployments, releases, advisories, open_exposures, history)
    latencies_ms: list[float] = []
    for day in range(51, 61):
        sl = 18 if day % 7 < 5 else 6
        t0 = time.perf_counter()
        upgrades = planner.build_plan(day, sl, deployments, releases, advisories, open_exposures, history)
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        _assert_stage2_invariants(upgrades, day, sl, deployments, releases, advisories, open_exposures)

    latencies_ms.sort()
    p99 = latencies_ms[min(len(latencies_ms) - 1, int(0.99 * len(latencies_ms)))]
    assert p99 < 100.0, f"p99 exceeded 100 ms: {latencies_ms}"
    assert max(latencies_ms) < 250.0, f"max exceeded 250 ms: {latencies_ms}"


def test_incremental_ssp_exact_matches_bruteforce_and_shrink_prices():
    """Verify _IncrementalSSP matches brute-force minimum initially and after every shrink_cap."""
    import itertools

    horizon = 3
    caps = [2, 2, 1]
    job_opts = [
        (900, [(0, 0), (1, 200), (2, 450)]),
        (800, [(0, 0), (1, 300), (2, 600)]),
        (650, [(0, 0)]),
        (700, [(1, 100), (2, 350)]),
        (500, [(0, 0), (2, 150)]),
        (600, [(0, 0), (1, 250)]),
    ]

    def eval_assign(a: list[int]) -> int:
        return sum(next((oc for ot, oc in job_opts[j][1] if ot == t), job_opts[j][0]) for j, t in enumerate(a))

    def brute_min(c: list[int]) -> int:
        choices = [[t for t, _ in opts] + [horizon] for _ch, opts in job_opts]
        best = 10**18
        for comb in itertools.product(*choices):
            if all(sum(1 for x in comb if x == t) <= c[t] for t in range(horizon)):
                best = min(best, eval_assign(list(comb)))
        return best

    ssp = planner._IncrementalSSP(job_opts, caps, horizon)
    assert eval_assign(ssp.assign) == brute_min(caps)

    cur_caps = list(caps)
    for t_shrink in (0, 1, 0, 2, 1):
        prices = ssp.exact_slot_prices()
        cur_val = eval_assign(ssp.assign)
        for t in range(horizon):
            if cur_caps[t] > 0:
                c_next = list(cur_caps)
                c_next[t] -= 1
                assert prices[t] == brute_min(c_next) - cur_val
        delta = ssp.shrink_cap(t_shrink)
        cur_caps[t_shrink] -= 1
        assert delta == prices[t_shrink]
        assert eval_assign(ssp.assign) == brute_min(cur_caps)
