"""Stage 1 Lane 1 conformance, persistence, crash-restart, and concurrency tests."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import pytest

STAGE_DIR = Path(__file__).resolve().parents[1]
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from app.api import handle_request
from app.domain import exposure_weight, parse_range_tuple, parse_version, version_in_ranges
from app.server import create_app
from app.state import ExposureService


def _stub_build_plan(
    day: int,
    slots: int,
    deployments: dict[str, dict],
    releases: dict[str, list[str]],
    advisories: dict[str, dict],
    open_exposures: list[dict],
    history: dict | None = None,
) -> list[dict[str, str]]:
    """Minimal Rule-3 & Rule-4 compliant policy (§14) for Lane 1 conformance tests."""
    if slots <= 0:
        return []
    day_mod = day % 7
    candidates: list[tuple[int, str, str, str, str]] = []
    for exp in open_exposures:
        dep_id = exp["deployment_id"]
        adv_id = exp["advisory_id"]
        pkg = exp["package"]
        dep = deployments[dep_id]
        if day_mod not in dep["windows"]:
            continue
        cur_ver = dep["packages"].get(pkg)
        if cur_ver is None:
            continue
        cur_t = parse_version(cur_ver)
        adv = advisories[adv_id]
        rngs = [parse_range_tuple(r) for r in adv["ranges"]]
        fix_ver: str | None = None
        for rel in releases.get(pkg, []):
            rel_t = parse_version(rel)
            if rel_t > cur_t and not version_in_ranges(rel_t, rngs):
                fix_ver = rel
                break
        if fix_ver is None:
            continue
        w = exposure_weight(
            dep["criticality"],
            adv["severity"],
            adv["exploited_day"],
            exp["fix_by"],
            day,
        )
        candidates.append((-w, dep_id, adv_id, pkg, fix_ver))

    candidates.sort()
    upgrades: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for _, dep_id, _, pkg, fix_ver in candidates:
        if len(upgrades) >= slots:
            break
        if (dep_id, pkg) in seen_pairs:
            continue
        seen_pairs.add((dep_id, pkg))
        upgrades.append({"deployment_id": dep_id, "package": pkg, "version": fix_ver})
    return upgrades


class Client:
    """Thin in-process HTTP helper exercising api.py + ExposureService."""

    def __init__(self, service: ExposureService) -> None:
        self.service = service

    def request(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        idem_key: str | None = None,
        json_body: object | None = None,
        raw_body: bytes | None = None,
        query: str = "",
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> tuple[int, dict | None]:
        headers: list[tuple[str, str]] = []
        if token is not None:
            headers.append(("authorization", f"Bearer {token}"))
        if idem_key is not None:
            headers.append(("idempotency-key", idem_key))
        if extra_headers:
            headers.extend(extra_headers)
        if raw_body is not None:
            body_bytes = raw_body
        elif json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
        else:
            body_bytes = b""
        status, text = handle_request(self.service, method, path, query, headers, body_bytes)
        parsed = json.loads(text) if text else None
        return status, parsed


def _default_reset_payload() -> dict:
    return {
        "teams": [
            {"team_id": "t1", "token": "team-1 tok!"},
            {"team_id": "t2", "token": "team-2 tok@"},
        ],
        "deployments": [
            {"deployment_id": "d1", "team_id": "t1", "criticality": 3, "windows": [5, 1]},
            {"deployment_id": "d1-a", "team_id": "t1", "criticality": 2, "windows": [0, 3]},
            {"deployment_id": "d2", "team_id": "t2", "criticality": 4, "windows": [2, 6]},
        ],
        "feed_token": "feed tok #1",
        "scanner_token": "scan tok #1",
        "ops_token": "ops tok #1",
    }


@pytest.fixture()
def env(tmp_path: Path):
    db_path = str(tmp_path / "exposure.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    client = Client(svc)
    status, _ = client.request("POST", "/_test/reset", json_body=_default_reset_payload())
    assert status == 204
    yield svc, client, db_path
    svc.close()


def test_health_and_fresh_export_import(tmp_path: Path) -> None:
    db1 = str(tmp_path / "db1.db")
    svc1 = ExposureService(db_path=db1, plan_fn=_stub_build_plan)
    c1 = Client(svc1)

    st, body = c1.request("GET", "/health")
    assert st == 200
    assert body == {"status": "ok"}

    # Export on fresh container without prior reset must succeed
    st, exported = c1.request("GET", "/_test/export")
    assert st == 200
    assert exported is not None

    # Import into another fresh service must succeed
    db2 = str(tmp_path / "db2.db")
    svc2 = ExposureService(db_path=db2, plan_fn=_stub_build_plan)
    c2 = Client(svc2)
    st, _ = c2.request("POST", "/_test/import", json_body=exported)
    assert st == 204

    # Reject foreign / tampered / non-object import with 422 changing nothing
    st, _ = c2.request("POST", "/_test/reset", json_body=_default_reset_payload())
    assert st == 204
    st, err = c2.request("POST", "/_test/import", json_body={"foreign": True})
    assert st == 422 and err["error"]["code"] == "validation_failed"

    tampered = json.loads(json.dumps(exported))
    tampered["state"]["highest_accepted_day"] = 99
    st, err = c2.request("POST", "/_test/import", json_body=tampered)
    assert st == 422 and err["error"]["code"] == "validation_failed"

    st, err = c2.request("POST", "/_test/import", raw_body=b"[1, 2, 3]")
    assert st == 422 and err["error"]["code"] == "validation_failed"

    # Existing state untouched after failed import
    st, dep = c2.request("GET", "/deployments/d1", token="ops tok #1")
    assert st == 200 and dep["deployment"]["windows"] == [5, 1]

    svc1.close()
    svc2.close()


def test_reset_validation_and_strict_json(env) -> None:
    _, c, _ = env
    # NaN / Infinity rejected
    st, err = c.request(
        "POST",
        "/_test/reset",
        raw_body=b'{"teams":[],"deployments":[],"feed_token":"f","scanner_token":"s","ops_token":"o","x":NaN}',
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"

    # Duplicate tokens across roles/teams rejected and changes nothing
    bad = _default_reset_payload()
    bad["teams"][1]["token"] = bad["feed_token"]
    st, err = c.request("POST", "/_test/reset", json_body=bad)
    assert st == 422 and err["error"]["code"] == "validation_failed"

    # Original tokens still work
    st, dep = c.request("GET", "/deployments/d1", token="team-1 tok!")
    assert st == 200
    assert dep["deployment"]["windows"] == [5, 1]  # Exact order preserved
    assert dep["deployment"]["last_scan_day"] is None

    # Trailing newline rejected by \Z regexes
    bad_rel = {"package": "libz\n", "version": "1.0.0", "day": 0}
    st, err = c.request(
        "POST", "/releases", token="feed tok #1", idem_key="r-nl", json_body=bad_rel
    )
    assert st == 422

    # Bool rejected where int expected
    bad_day = {"package": "libz", "version": "1.0.0", "day": True}
    st, err = c.request(
        "POST", "/releases", token="feed tok #1", idem_key="r-bool", json_body=bad_day
    )
    assert st == 422

    # Extra nested object field rejected
    bad_adv = {
        "advisory_id": "A1",
        "package": "libz",
        "ranges": [{"introduced": None, "fixed": None, "extra": 1}],
        "severity": 0,
        "likelihood": 0,
        "day": 0,
    }
    st, err = c.request(
        "POST", "/advisories", token="feed tok #1", idem_key="a-extra", json_body=bad_adv
    )
    assert st == 422


def test_check_order_and_idempotency_non_consumption(env) -> None:
    _, c, _ = env
    # 1. Missing token -> 401 before 403/404/422
    st, err = c.request("POST", "/deployments/missing/scans", raw_body=b"bad")
    assert st == 401 and err["error"]["code"] == "unauthenticated"

    # 2. Forbidden role -> 403 before 404/422
    st, err = c.request(
        "POST",
        "/deployments/missing/scans",
        token="feed tok #1",
        idem_key="k-shared",
        raw_body=b"bad",
    )
    assert st == 403 and err["error"]["code"] == "forbidden"

    # 3. Unknown path id -> 404 before 422 (and does NOT consume idem_key)
    st, err = c.request(
        "POST",
        "/deployments/missing/scans",
        token="scan tok #1",
        idem_key="k-shared",
        raw_body=b"bad",
    )
    assert st == 404 and err["error"]["code"] == "not_found"

    # Team accessing another team's deployment -> 404 not 403
    st, err = c.request("GET", "/deployments/d2", token="team-1 tok!")
    assert st == 404 and err["error"]["code"] == "not_found"

    # 4. Validation failure (422) MUST NOT consume Idempotency-Key
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-reuse-after-422",
        json_body={"package": "libz", "version": "01.0.0", "day": 1},
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"

    # Same key now succeeds on valid request!
    st, body = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-reuse-after-422",
        json_body={"package": "libz", "version": "1.0.0", "day": 5},
    )
    assert st == 201 and body["release"]["day"] == 5

    # Step 6 refusal (409 stale_time) IS stored under Idempotency-Key
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-stale",
        json_body={"package": "libz", "version": "1.1.0", "day": 2},
    )
    assert st == 409 and err["error"]["code"] == "stale_time"

    # Different body with same key -> 409 idempotency_key_reuse (without overwriting)
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-stale",
        json_body={"package": "libz", "version": "1.1.0", "day": 6},
    )
    assert st == 409 and err["error"]["code"] == "idempotency_key_reuse"

    # Replaying original stale body returns original 409 stale_time
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-stale",
        json_body={"package": "libz", "version": "1.1.0", "day": 2},
    )
    assert st == 409 and err["error"]["code"] == "stale_time"

    # Advance day to 10; replay of day-5 release STILL returns 201 before stale_time!
    st, _ = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-adv10",
        json_body={"package": "libz", "version": "1.1.0", "day": 10},
    )
    assert st == 201
    st, replay = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="k-reuse-after-422",
        json_body={"package": "libz", "version": "1.0.0", "day": 5},
    )
    assert st == 201 and replay["release"]["day"] == 5


def test_token_rotation_and_caller_scoped_idempotency(env) -> None:
    _, c, _ = env
    # role: "ops" rejected with 422
    st, err = c.request(
        "POST",
        "/tokens",
        token="ops tok #1",
        idem_key="tok-ops-422",
        json_body={"role": "ops", "token": "new-ops", "day": 1},
    )
    assert st == 422

    # Release at day 5 under initial feed token
    st, _ = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="feed-rel-1",
        json_body={"package": "libz", "version": "1.0.0", "day": 5},
    )
    assert st == 201

    # Check stale_time before unknown team_id
    st, err = c.request(
        "POST",
        "/tokens",
        token="ops tok #1",
        idem_key="tok-stale-vs-404",
        json_body={"team_id": "no-such-team", "token": "brand-new", "day": 3},
    )
    assert st == 409 and err["error"]["code"] == "stale_time"

    # Check unknown team_id (404) BEFORE token_taken (409)
    st, err = c.request(
        "POST",
        "/tokens",
        token="ops tok #1",
        idem_key="tok-404-vs-taken",
        json_body={"team_id": "no-such-team", "token": "feed tok #1", "day": 6},
    )
    assert st == 404 and err["error"]["code"] == "not_found"

    # Rotate feed token; response omits secret token
    st, body = c.request(
        "POST",
        "/tokens",
        token="ops tok #1",
        idem_key="tok-rot-feed",
        json_body={"role": "feed", "token": "feed tok #2", "day": 6},
    )
    assert st == 200
    assert body == {"token": {"role": "feed", "day": 6}}

    # Old token is now unknown (401)
    st, _ = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="feed-rel-2",
        json_body={"package": "libz", "version": "1.1.0", "day": 6},
    )
    assert st == 401

    # Historical token rejected with 409 token_taken
    st, err = c.request(
        "POST",
        "/tokens",
        token="ops tok #1",
        idem_key="tok-reuse-old",
        json_body={"role": "scanner", "token": "feed tok #1", "day": 6},
    )
    assert st == 409 and err["error"]["code"] == "token_taken"

    # Idempotency key survives token rotation!
    st, replay = c.request(
        "POST",
        "/releases",
        token="feed tok #2",
        idem_key="feed-rel-1",
        json_body={"package": "libz", "version": "1.0.0", "day": 5},
    )
    assert st == 201 and replay["release"]["version"] == "1.0.0"


def test_exposures_lifecycle_tuple_pagination_and_summary(env) -> None:
    _, c, _ = env
    # Release >30 packages + versions including 1.9.0 and 1.10.0
    pkgs = [f"pkg-{i:02d}" for i in range(35)]
    for i, p in enumerate(pkgs):
        st, _ = c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key=f"rel-{i}-190",
            json_body={"package": p, "version": "1.9.0", "day": 1},
        )
        assert st == 201
        st, _ = c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key=f"rel-{i}-1100",
            json_body={"package": p, "version": "1.10.0", "day": 1},
        )
        assert st == 201

    # Unreleased version -> 409 unknown_release
    st, err = c.request(
        "POST",
        "/deployments/d1/scans",
        token="scan tok #1",
        idem_key="scan-unrel",
        json_body={"day": 2, "packages": [{"package": "pkg-00", "version": "9.9.9"}]},
    )
    assert st == 409 and err["error"]["code"] == "unknown_release"

    # Scan with 35 packages (>30) MUST succeed (no 422 cap at 30)
    st, dep = c.request(
        "POST",
        "/deployments/d1/scans",
        token="scan tok #1",
        idem_key="scan-35",
        json_body={
            "day": 2,
            "packages": [{"package": p, "version": "1.9.0"} for p in reversed(pkgs)],
        },
    )
    assert st == 200
    assert [p["package"] for p in dep["deployment"]["packages"]] == pkgs  # sorted

    # Scan d1-a as well for tuple pagination test ("d1" < "d1-a", though "d1-a/A1" < "d1/Z9" in raw string!)
    st, _ = c.request(
        "POST",
        "/deployments/d1-a/scans",
        token="scan tok #1",
        idem_key="scan-d1a",
        json_body={"day": 2, "packages": [{"package": "pkg-00", "version": "1.9.0"}]},
    )
    assert st == 200

    # Publish advisories: Z9 (open-ended null/null) and A1 (severity 95 -> +7)
    st, _ = c.request(
        "POST",
        "/advisories",
        token="feed tok #1",
        idem_key="adv-z9",
        json_body={
            "advisory_id": "Z9",
            "package": "pkg-00",
            "ranges": [{"introduced": None, "fixed": None}],
            "severity": 40,
            "likelihood": 100,
            "day": 3,
        },
    )
    assert st == 201
    st, _ = c.request(
        "POST",
        "/advisories",
        token="feed tok #1",
        idem_key="adv-a1",
        json_body={
            "advisory_id": "A1",
            "package": "pkg-00",
            "ranges": [{"introduced": "1.0.0", "fixed": "1.10.0"}],
            "severity": 95,
            "likelihood": 500,
            "day": 3,
        },
    )
    assert st == 201

    # Verify tuple order: (d1, A1), (d1, Z9), (d1-a, A1), (d1-a, Z9)
    st, page1 = c.request("GET", "/exposures", token="team-1 tok!", query="limit=2")
    assert st == 200
    assert [(e["deployment_id"], e["advisory_id"]) for e in page1["exposures"]] == [
        ("d1", "A1"),
        ("d1", "Z9"),
    ]
    assert page1["has_more"] is True

    # Crucial tuple pagination check: after=d1/Z9 MUST return (d1-a, A1), (d1-a, Z9)!
    st, page2 = c.request(
        "GET", "/exposures", token="team-1 tok!", query="limit=10&after=d1/Z9"
    )
    assert st == 200
    assert [(e["deployment_id"], e["advisory_id"]) for e in page2["exposures"]] == [
        ("d1-a", "A1"),
        ("d1-a", "Z9"),
    ]
    assert page2["has_more"] is False

    # Invalid after / limit -> 422; other team's deployment_id -> 404
    assert c.request("GET", "/exposures", token="ops tok #1", query="limit=0")[0] == 422
    assert c.request("GET", "/exposures", token="ops tok #1", query="after=bad")[0] == 422
    assert (
        c.request("GET", "/exposures", token="team-1 tok!", query="deployment_id=d2")[0]
        == 404
    )

    # Rescan d1 with 1.10.0: closes A1, keeps Z9 open with ORIGINAL opened_day=3, fix_by=93, updated version=1.10.0!
    st, _ = c.request(
        "POST",
        "/deployments/d1/scans",
        token="scan tok #1",
        idem_key="scan-d1-upgrade",
        json_body={"day": 10, "packages": [{"package": "pkg-00", "version": "1.10.0"}]},
    )
    assert st == 200
    st, d1_exps = c.request(
        "GET", "/exposures", token="ops tok #1", query="deployment_id=d1"
    )
    assert st == 200 and len(d1_exps["exposures"]) == 1
    z9 = d1_exps["exposures"][0]
    assert z9["advisory_id"] == "Z9"
    assert z9["version"] == "1.10.0"
    assert z9["opened_day"] == 3
    assert z9["fix_by"] == 93

    # Flag Z9 exploited on day 11, change d1 criticality to 5 on day 12 (does NOT move fix_by)
    st, _ = c.request(
        "POST",
        "/advisories/Z9/exploited",
        token="feed tok #1",
        idem_key="exp-z9",
        json_body={"day": 11},
    )
    assert st == 200
    st, _ = c.request(
        "POST",
        "/deployments/d1/changes",
        token="ops tok #1",
        idem_key="chg-d1",
        json_body={"day": 12, "criticality": 5},
    )
    assert st == 200

    # Summary on day 12:
    # d1/Z9: crit 5 * sev 40 * 10 (exploited) * 1 (12 <= 93) = 2000
    # d1-a/A1: crit 2 * sev 95 * 1 * 5 (12 > 10) = 950
    # d1-a/Z9: crit 2 * sev 40 * 10 * 1 = 800
    # Total = 3750, open=3, overdue=1, exploited_open=2
    st, summary = c.request("GET", "/summary", token="ops tok #1")
    assert st == 200
    assert summary == {
        "day": 12,
        "open_exposures": 3,
        "overdue": 1,
        "exploited_open": 2,
        "risk": 3750,
    }


def test_plan_stale_overdue_guard_slots_zero_and_postcheck(tmp_path: Path) -> None:
    captured: list[dict] = []

    def spy_plan(day, slots, deployments, releases, advisories, open_exposures, history=None):
        captured.append(
            {
                "day": day,
                "slots": slots,
                "open_exposures": [dict(e) for e in open_exposures],
                "history": history,
            }
        )
        # Mutate copies to confirm live state is protected
        deployments["d1"]["criticality"] = 999
        return _stub_build_plan(
            day, slots, deployments, releases, advisories, open_exposures, history
        )

    db_path = str(tmp_path / "plan.db")
    svc = ExposureService(db_path=db_path, plan_fn=spy_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="r1",
            json_body={"package": "libz", "version": "1.0.0", "day": 0},
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="r2",
            json_body={"package": "libz", "version": "1.2.0", "day": 0},
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="s1",
            json_body={"day": 1, "packages": [{"package": "libz", "version": "1.0.0"}]},
        )[0]
        == 200
    )
    # Severity 95 -> fix_by = 1 + 7 = 8. Highest accepted day is 1.
    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="a1",
            json_body={
                "advisory_id": "A1",
                "package": "libz",
                "ranges": [{"introduced": "1.0.0", "fixed": "1.2.0"}],
                "severity": 95,
                "likelihood": 100,
                "day": 1,
            },
        )[0]
        == 201
    )

    # Plan for day 1 (d1 window [5, 1] includes day 1%7=1) with slots=0
    st, p0 = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="p0",
        json_body={"day": 1, "slots": 0},
    )
    assert st == 201 and p0["plan"] == {"day": 1, "slots": 0, "upgrades": []}
    # Re-planning day 1 -> 409 already_planned
    st, err = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="p0-dup",
        json_body={"day": 1, "slots": 1},
    )
    assert st == 409 and err["error"]["code"] == "already_planned"

    # Plan for day 12 (12%7 = 5 in d1 windows): highest_accepted_day before call is 1,
    # fix_by is 8, so 12 > 8 MUST set overdue=True in open_exposures passed to build_plan!
    st, p12 = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="p12",
        json_body={"day": 12, "slots": 5},
    )
    assert st == 201
    assert p12["plan"]["upgrades"] == [
        {"deployment_id": "d1", "package": "libz", "version": "1.2.0"}
    ]
    assert captured[-1]["open_exposures"][0]["overdue"] is True
    assert captured[-1]["history"] == {"past_plan_slots": [(1, 0)]}

    # Live state was not mutated by spy_plan
    st, dep = c.request("GET", "/deployments/d1", token="ops tok #1")
    assert st == 200 and dep["deployment"]["criticality"] == 3
    svc.close()

    # Verify defense-in-depth post-check catches Rule 4 violation
    def broken_planner(*args, **kwargs):
        return []

    svc_bad = ExposureService(db_path=db_path, plan_fn=broken_planner)
    c_bad = Client(svc_bad)
    st, err = c_bad.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="p19",
        json_body={"day": 19, "slots": 1},
    )
    assert st == 500 and err["error"]["code"] == "internal_error"
    svc_bad.close()


def test_sqlite_reload_export_import_and_concurrency(tmp_path: Path) -> None:
    db_path = str(tmp_path / "conc.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

    # 50-way concurrency: 25 identical Idempotency-Key retries + 25 distinct releases
    def worker(idx: int):
        if idx < 25:
            return c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="concurrent-same",
                json_body={"package": "libz", "version": "1.0.0", "day": 5},
            )
        return c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key=f"concurrent-uniq-{idx}",
            json_body={"package": "libz", "version": f"1.{idx}.0", "day": 5},
        )

    with ThreadPoolExecutor(max_workers=50) as pool:
        results = list(pool.map(worker, range(50)))

    assert all(st == 201 for st, _ in results)
    assert len({json.dumps(b, sort_keys=True) for _, b in results[:25]}) == 1

    # Export before close, reload from SQLite, verify export matches
    st, exp1 = c.request("GET", "/_test/export")
    assert st == 200
    svc.close()

    svc_reloaded = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc_reloaded)
    st, exp2 = c2.request("GET", "/_test/export")
    assert st == 200 and exp1 == exp2

    # Replay after reload
    st, replay = c2.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="concurrent-same",
        json_body={"package": "libz", "version": "1.0.0", "day": 5},
    )
    assert st == 201 and replay["release"]["version"] == "1.0.0"
    svc_reloaded.close()


async def _asgi_call(
    asgi_app,
    method: str,
    path: str,
    *,
    query: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
) -> tuple[int, dict | None]:
    sent: list[dict] = []
    req_sent = False

    async def receive():
        nonlocal req_sent
        if not req_sent:
            req_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict):
        sent.append(msg)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query,
        "headers": headers or [],
    }
    await asgi_app(scope, receive, send)
    status = sent[0]["status"]
    resp_bytes = b"".join(m.get("body", b"") for m in sent[1:])
    return status, (json.loads(resp_bytes.decode("utf-8")) if resp_bytes else None)


def test_asgi_server_lifespan_and_persistence(tmp_path: Path) -> None:
    """Verify raw ASGI server.create_app() lifespan, 204/200/201 responses, and SQLite reload."""
    db_path = str(tmp_path / "asgi.db")

    async def run_phase1():
        asgi = create_app(db_path=db_path, plan_fn=_stub_build_plan)
        st, body = await _asgi_call(asgi, "GET", "/health")
        assert st == 200 and body == {"status": "ok"}

        st, body = await _asgi_call(
            asgi,
            "POST",
            "/_test/reset",
            body=json.dumps(_default_reset_payload()).encode("utf-8"),
        )
        assert st == 204 and body is None

        st, body = await _asgi_call(
            asgi,
            "POST",
            "/releases",
            headers=[
                (b"authorization", b"Bearer feed tok #1"),
                (b"idempotency-key", b"asgi-rel-1"),
            ],
            body=json.dumps({"package": "libz", "version": "1.0.0", "day": 4}).encode("utf-8"),
        )
        assert st == 201 and body["release"]["day"] == 4

        # Shutdown lifespan closes SQLite cleanly
        events = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        out: list[dict] = []

        async def l_recv():
            return next(events)

        async def l_send(msg):
            out.append(msg)

        await asgi({"type": "lifespan"}, l_recv, l_send)
        assert out[-1]["type"] == "lifespan.shutdown.complete"

    async def run_phase2():
        asgi2 = create_app(db_path=db_path, plan_fn=_stub_build_plan)
        st, body = await _asgi_call(
            asgi2,
            "POST",
            "/releases",
            headers=[
                (b"authorization", b"Bearer feed tok #1"),
                (b"idempotency-key", b"asgi-rel-1"),
            ],
            body=json.dumps({"package": "libz", "version": "1.0.0", "day": 4}).encode("utf-8"),
        )
        assert st == 201 and body["release"]["day"] == 4

    asyncio.run(run_phase1())
    asyncio.run(run_phase2())
