"""Stage 2 Lane 1 conformance, 4-ecosystem, migration, persistence, concurrency, and UI tests."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
from urllib.parse import urlsplit

import pytest

STAGE_DIR = Path(__file__).resolve().parents[1]
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from app.api import handle_http_request, handle_request  # noqa: E402
from app.dashboard import DASHBOARD_HTML  # noqa: E402
from app.domain import (  # noqa: E402
    ECOSYSTEMS,
    exposure_weight,
    parse_range_tuple,
    parse_version,
    upgrade_slot_cost,
    version_in_ranges,
)
from app.server import create_app  # noqa: E402
from app.state import ExposureService  # noqa: E402
from app.validation import compute_export_checksum  # noqa: E402


def _stub_build_plan(
    day: int,
    slots: int,
    deployments: dict[str, dict],
    releases: dict[tuple[str, str], list[str]],
    advisories: dict[str, dict],
    open_exposures: list[dict],
    history: dict | None = None,
) -> list[dict[str, str]]:
    """Stage 2 Rule-3 & Rule-4 compliant starting policy for Lane 1 conformance tests."""
    del history
    if slots <= 0:
        return []
    day_mod = day % 7
    candidates: list[tuple[int, str, str, str, str, str]] = []
    for exp in open_exposures:
        dep_id = exp["deployment_id"]
        adv_id = exp["advisory_id"]
        eco = exp["ecosystem"]
        pkg = exp["package"]
        dep = deployments[dep_id]
        if day_mod not in dep["windows"]:
            continue
        if any(start <= day <= until for start, until in dep["freezes"]):
            continue
        cur_ver = dep["packages"].get((eco, pkg))
        if cur_ver is None:
            continue
        cur_t = parse_version(eco, cur_ver)
        adv = advisories[adv_id]
        rngs = [parse_range_tuple(eco, r) for r in adv["ranges"]]
        fix_ver: str | None = None
        for rel in releases.get((eco, pkg), []):
            rel_t = parse_version(eco, rel)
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
        candidates.append((-w, dep_id, adv_id, eco, pkg, fix_ver))

    candidates.sort()
    upgrades: list[dict[str, str]] = []
    seen_triples: set[tuple[str, str, str]] = set()
    used_shared: set[tuple[str, str, tuple]] = set()
    used_slots = 0

    for _, dep_id, _, eco, pkg, fix_ver in candidates:
        triple = (dep_id, eco, pkg)
        if triple in seen_triples:
            continue
        if eco == "plain":
            if used_slots + 1 > slots:
                continue
            used_slots += 1
        else:
            shared_key = (eco, pkg, parse_version(eco, fix_ver))
            if shared_key not in used_shared:
                if used_slots + 1 > slots:
                    continue
                used_shared.add(shared_key)
                used_slots += 1
        seen_triples.add(triple)
        upgrades.append(
            {
                "deployment_id": dep_id,
                "ecosystem": eco,
                "package": pkg,
                "version": fix_ver,
            }
        )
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


def _start_http_server(service: ExposureService) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            parts = urlsplit(self.path)
            headers = [(k, v) for k, v in self.headers.items()]
            status, ctype, resp = handle_http_request(
                service, method, parts.path, parts.query, headers, body
            )
            self.send_response(status)
            if status != 204:
                payload = resp.encode("utf-8")
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def test_version_parsers_and_edge_cases() -> None:
    # Global length, ASCII, and trailing newline checks
    for eco in ECOSYSTEMS:
        with pytest.raises(ValueError):
            parse_version(eco, "1.0.0\n")
        with pytest.raises(ValueError):
            parse_version(eco, "1.0.\u0660")  # Arabic-Indic digit zero
        with pytest.raises(ValueError):
            parse_version(eco, "1." + "0." * 31 + "0")  # > 64 chars

    # plain
    assert parse_version("plain", "1.9.0") < parse_version("plain", "1.10.0")
    with pytest.raises(ValueError):
        parse_version("plain", "01.0.0")

    # wren: numeric pre-release > alphanumeric; build metadata ignored and allows >9 digits / leading zeros
    wren_ordered = [
        "1.0.0-01a",
        "1.0.0-alpha",
        "1.0.0-alpha.beta",
        "1.0.0-alpha.1",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0-1",
        "1.0.0",
    ]
    for a, b in zip(wren_ordered, wren_ordered[1:]):
        assert parse_version("wren", a) < parse_version("wren", b)
    assert parse_version("wren", "1.0.0+001") == parse_version("wren", "1.0.0+1234567890123")
    assert parse_version("wren", "1.0.0-rc.1+exp.1") == parse_version("wren", "1.0.0-rc.1+exp.2")
    with pytest.raises(ValueError):
        parse_version("wren", "1.0.0-01")
    with pytest.raises(ValueError):
        parse_version("wren", "1.0.0-1234567890")

    # heron: epoch!, 1-5 numbers, trailing zeros equal, .dev < a < b < rc < none < .post
    heron_ordered = [
        "1.0.dev0",
        "1.0a1",
        "1.0b1",
        "1.0rc1",
        "1.0",
        "1.0.post1",
        "9.0",
        "1!0.1",
    ]
    for a, b in zip(heron_ordered, heron_ordered[1:]):
        assert parse_version("heron", a) < parse_version("heron", b)
    assert parse_version("heron", "2") == parse_version("heron", "2.0")
    assert parse_version("heron", "2.0") == parse_version("heron", "0!2.0.0")
    assert parse_version("heron", "1.2.3.4.5") < parse_version("heron", "1.2.3.4.6")
    with pytest.raises(ValueError):
        parse_version("heron", "1.2.3.4.5.6")
    with pytest.raises(ValueError):
        parse_version("heron", "1.0a1.post1")

    # crane: epoch:, upstream starting with digit, -revision, ~ < end < A-Z < a-z < . < +
    assert parse_version("crane", "1.0~") == parse_version("crane", "1.0~0")
    assert parse_version("crane", "1.0~") < parse_version("crane", "1.0")
    assert parse_version("crane", "1a") == parse_version("crane", "1a0")
    assert parse_version("crane", "1.0a~") < parse_version("crane", "1.0a")
    assert parse_version("crane", "1.0a") < parse_version("crane", "1.0.")
    assert parse_version("crane", "1.0.") < parse_version("crane", "1.0+")
    assert parse_version("crane", "1.0Z") < parse_version("crane", "1.0a")
    assert parse_version("crane", "0:1.0") == parse_version("crane", "1.0-0")
    assert parse_version("crane", "1.0-0") == parse_version("crane", "01.00-00")
    assert parse_version("crane", "9.9") < parse_version("crane", "1:0.1")
    for bad_crane in ("1.0-1-2", "1.0-", "01:1.0", "1234567890", "1.0-1234567890", "a1.0"):
        with pytest.raises(ValueError):
            parse_version("crane", bad_crane)


def test_ecosystems_equivalence_spelling_and_query_precedence(env) -> None:
    _, c, _ = env
    # Explicit null or invalid ecosystem -> 422
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="bad-eco-null",
            json_body={"ecosystem": None, "package": "libz", "version": "1.0.0", "day": 0},
        )[0]
        == 422
    )
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="bad-eco-str",
            json_body={"ecosystem": "pip", "package": "libz", "version": "1.0.0", "day": 0},
        )[0]
        == 422
    )

    # Release heron libz 2.0, then reject equivalent 2.0.0 -> 409 already_released
    st, rel = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="rel-h1",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.0", "day": 1},
    )
    assert st == 201 and rel == {
        "release": {"ecosystem": "heron", "package": "libz", "version": "2.0", "day": 1}
    }
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="rel-h1-eq",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.0.0", "day": 1},
    )
    assert st == 409 and err["error"]["code"] == "already_released"

    # Also release plain libz (omitted ecosystem) and wren libz and crane libz
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="rel-p1",
            json_body={"package": "libz", "version": "1.0.0", "day": 1},
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="rel-w1",
            json_body={"ecosystem": "wren", "package": "libz", "version": "1.0.0", "day": 1},
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="rel-c1",
            json_body={"ecosystem": "crane", "package": "libz", "version": "1.0", "day": 1},
        )[0]
        == 201
    )

    # Advisory with equal bounds in heron (2.0 >= 2.0.0) -> 422
    st, _ = c.request(
        "POST",
        "/advisories",
        token="feed tok #1",
        idem_key="adv-eq",
        json_body={
            "advisory_id": "A-EQ",
            "ecosystem": "heron",
            "package": "libz",
            "ranges": [{"introduced": "2.0", "fixed": "2.0.0"}],
            "severity": 50,
            "likelihood": 100,
            "day": 1,
        },
    )
    assert st == 422

    # Valid advisories across ecosystems
    for aid, eco, fixed in (("A-H", "heron", "3.0"), ("A-P", "plain", "2.0.0"), ("A-W", "wren", "2.0.0")):
        body = {
            "advisory_id": aid,
            "package": "libz",
            "ranges": [{"introduced": None, "fixed": fixed}],
            "severity": 70,
            "likelihood": 100,
            "day": 1,
        }
        if eco != "plain":
            body["ecosystem"] = eco
        st, _ = c.request(
            "POST", "/advisories", token="feed tok #1", idem_key=f"adv-{aid}", json_body=body
        )
        assert st == 201

    # Duplicate scan check: omitted ecosystem ("plain") + explicit "plain" -> 422
    st, _ = c.request(
        "POST",
        "/deployments/d1/scans",
        token="scan tok #1",
        idem_key="scan-dup-plain",
        json_body={
            "day": 1,
            "packages": [
                {"package": "libz", "version": "1.0.0"},
                {"ecosystem": "plain", "package": "libz", "version": "1.0.0"},
            ],
        },
    )
    assert st == 422

    # Scan with equivalent spelling ("0!2.0.0") & all 4 ecosystems; verify sorted by (ecosystem, package)
    st, dep = c.request(
        "POST",
        "/deployments/d1/scans",
        token="scan tok #1",
        idem_key="scan-multi",
        json_body={
            "day": 1,
            "packages": [
                {"ecosystem": "wren", "package": "libz", "version": "1.0.0+build.9"},
                {"package": "libz", "version": "1.0.0"},
                {"ecosystem": "heron", "package": "libz", "version": "0!2.0.0"},
                {"ecosystem": "crane", "package": "libz", "version": "0:1.0-0"},
            ],
        },
    )
    assert st == 200
    assert dep["deployment"]["packages"] == [
        {"ecosystem": "crane", "package": "libz", "version": "0:1.0-0"},
        {"ecosystem": "heron", "package": "libz", "version": "0!2.0.0"},
        {"ecosystem": "plain", "package": "libz", "version": "1.0.0"},
        {"ecosystem": "wren", "package": "libz", "version": "1.0.0+build.9"},
    ]

    # GET /exposures?ecosystem= empty or invalid -> 422 BEFORE deployment_id 404 lookup
    st, err = c.request(
        "GET", "/exposures", token="ops tok #1", query="ecosystem=&deployment_id=missing"
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"
    st, err = c.request(
        "GET", "/exposures", token="ops tok #1", query="ecosystem=pip&deployment_id=missing"
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"

    # Filtered pagination & has_more reflects ecosystem-filtered stream
    st, page = c.request(
        "GET", "/exposures", token="team-1 tok!", query="ecosystem=heron&limit=1"
    )
    assert st == 200 and len(page["exposures"]) == 1 and page["has_more"] is False
    assert page["exposures"][0]["version"] == "0!2.0.0"


def test_yanks_freezes_and_slot_sharing_plans(env) -> None:
    _, c, _ = env
    # Release heron libz: 2.0, 2.1, 2.2
    for ver in ("2.0", "2.1", "2.2"):
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key=f"rel-h-{ver}",
                json_body={"ecosystem": "heron", "package": "libz", "version": ver, "day": 1},
            )[0]
            == 201
        )
    # Release plain libp: 1.0.0, 1.1.0
    for ver in ("1.0.0", "1.1.0"):
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key=f"rel-p-{ver}",
                json_body={"package": "libp", "version": ver, "day": 1},
            )[0]
            == 201
        )

    # Advisories
    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="adv-h",
            json_body={
                "advisory_id": "A-H",
                "ecosystem": "heron",
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": "2.1"}],
                "severity": 80,
                "likelihood": 100,
                "day": 1,
            },
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="adv-p",
            json_body={
                "advisory_id": "A-P",
                "package": "libp",
                "ranges": [{"introduced": None, "fixed": "1.1.0"}],
                "severity": 50,
                "likelihood": 100,
                "day": 1,
            },
        )[0]
        == 201
    )

    # Scan d1, d1-a, d2 (all have window 0 on day 7? Wait: d1:[5,1], d1-a:[0,3], d2:[2,6].
    # On day 7: 7%7=0 (only d1-a). Let's change d1 and d2 windows to include 0, or plan on day 0? No, day=1 -> day 7%7=0)
    assert (
        c.request(
            "POST",
            "/deployments/d1/changes",
            token="ops tok #1",
            idem_key="chg-d1-w0",
            json_body={"day": 1, "windows": [0, 5]},
        )[0]
        == 200
    )
    assert (
        c.request(
            "POST",
            "/deployments/d2/changes",
            token="ops tok #1",
            idem_key="chg-d2-w0",
            json_body={"day": 1, "windows": [0, 6]},
        )[0]
        == 200
    )

    for did in ("d1", "d1-a", "d2"):
        assert (
            c.request(
                "POST",
                "/deployments/" + did + "/scans",
                token="scan tok #1",
                idem_key=f"sc-{did}",
                json_body={
                    "day": 2,
                    "packages": [
                        {"ecosystem": "heron", "package": "libz", "version": "2.0.0"},
                        {"package": "libp", "version": "1.0.0"},
                    ],
                },
            )[0]
            == 200
        )

    # Yank heron libz 2.1 via equivalent spelling 2.1.0 -> returns "2.1" (as originally released)
    st, ynk = c.request(
        "POST",
        "/yanks",
        token="feed tok #1",
        idem_key="ynk-1",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.1.0", "day": 3},
    )
    assert st == 200 and ynk == {
        "yank": {"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 3}
    }
    # Re-yank -> 409 already_yanked
    st, err = c.request(
        "POST",
        "/yanks",
        token="feed tok #1",
        idem_key="ynk-2",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.1", "day": 3},
    )
    assert st == 409 and err["error"]["code"] == "already_yanked"
    # Yank unknown -> 409 unknown_release
    st, err = c.request(
        "POST",
        "/yanks",
        token="feed tok #1",
        idem_key="ynk-3",
        json_body={"ecosystem": "heron", "package": "libz", "version": "9.9", "day": 3},
    )
    assert st == 409 and err["error"]["code"] == "unknown_release"
    # Re-release yanked -> 409 already_released
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="rel-ynk-dup",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.1.0", "day": 3},
    )
    assert st == 409 and err["error"]["code"] == "already_released"
    # Scanning yanked version remains 200
    assert (
        c.request(
            "POST",
            "/deployments/d2/scans",
            token="scan tok #1",
            idem_key="sc-d2-ynk",
            json_body={
                "day": 3,
                "packages": [
                    {"ecosystem": "heron", "package": "libz", "version": "2.1"},
                    {"package": "libp", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )

    # Freezes validation and §4 order
    # Bad dates (until < from) -> 422 BEFORE unknown deployment 404
    st, err = c.request(
        "POST",
        "/freezes",
        token="ops tok #1",
        idem_key="frz-422-dates",
        json_body={"deployment_id": "missing", "from": 5, "until": 4, "day": 3},
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"
    # Stale time -> 409 BEFORE unknown deployment 404
    st, err = c.request(
        "POST",
        "/freezes",
        token="ops tok #1",
        idem_key="frz-stale",
        json_body={"deployment_id": "missing", "from": 5, "until": 6, "day": 2},
    )
    assert st == 409 and err["error"]["code"] == "stale_time"
    # Other team's deployment -> 404 recorded under Idempotency-Key
    st, err = c.request(
        "POST",
        "/freezes",
        token="team-1 tok!",
        idem_key="frz-other-team",
        json_body={"deployment_id": "d2", "from": 6, "until": 8, "day": 4},
    )
    assert st == 404 and err["error"]["code"] == "not_found"
    st, err2 = c.request(
        "POST",
        "/freezes",
        token="team-1 tok!",
        idem_key="frz-other-team",
        json_body={"deployment_id": "d2", "from": 6, "until": 8, "day": 4},
    )
    assert st == 404 and err2 == err

    # Team t1 freezes d1-a for [6, 8], ops adds overlapping freeze [7, 10]
    st, frz = c.request(
        "POST",
        "/freezes",
        token="team-1 tok!",
        idem_key="frz-d1a",
        json_body={"deployment_id": "d1-a", "from": 6, "until": 8, "day": 4},
    )
    assert st == 201 and frz == {
        "freeze": {"deployment_id": "d1-a", "from": 6, "until": 8, "day": 4}
    }
    assert (
        c.request(
            "POST",
            "/freezes",
            token="ops tok #1",
            idem_key="frz-d1a-2",
            json_body={"deployment_id": "d1-a", "from": 7, "until": 10, "day": 4},
        )[0]
        == 201
    )

    # Scan d2 back to heron 2.0 so d1 and d2 both share heron 2.2 upgrade on day 7 (0%7=0)
    assert (
        c.request(
            "POST",
            "/deployments/d2/scans",
            token="scan tok #1",
            idem_key="sc-d2-back",
            json_body={
                "day": 5,
                "packages": [
                    {"ecosystem": "heron", "package": "libz", "version": "2.0"},
                    {"package": "libp", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )

    # Plan on day 7 with slots=2:
    # - d1-a is frozen on day 7 -> excluded
    # - d1 + d2 heron libz -> 2.2 (skips yanked 2.1!) takes 1 slot shared!
    # - d2 (crit 4) plain libp -> 1.1.0 takes 2nd slot (plain takes 1 each)
    st, p7 = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="plan-7",
        json_body={"day": 7, "slots": 2},
    )
    assert st == 201
    upgrades = p7["plan"]["upgrades"]
    assert upgrade_slot_cost(upgrades) == 2
    assert all(u["deployment_id"] != "d1-a" for u in upgrades)
    assert {
        (u["deployment_id"], u["ecosystem"], u["package"], u["version"]) for u in upgrades
    } == {
        ("d1", "heron", "libz", "2.2"),
        ("d2", "heron", "libz", "2.2"),
        ("d2", "plain", "libp", "1.1.0"),
    }


def test_stage1_export_import_and_idempotency_canonicalization(tmp_path: Path) -> None:
    db_path = str(tmp_path / "s2.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)

    # Construct an exact Stage 1 export document (v1) including a Stage 1 idempotency record
    req_body_s1 = {"package": "libz", "version": "1.0.0", "day": 2}
    canon_s1 = json.dumps(req_body_s1, sort_keys=True, separators=(",", ":"))
    resp_s1 = json.dumps(
        {"release": {"package": "libz", "version": "1.0.0", "day": 2}},
        separators=(",", ":"),
    )
    state_v1 = {
        "highest_accepted_day": 5,
        "teams": [{"team_id": "t1", "token": "t1-tok"}],
        "role_tokens": {"feed": "f-tok", "scanner": "s-tok", "ops": "o-tok"},
        "used_tokens": ["f-tok", "o-tok", "s-tok", "t1-tok"],
        "deployments": [
            {
                "deployment_id": "d1",
                "team_id": "t1",
                "criticality": 3,
                "windows": [0, 3],
                "packages": [{"package": "libz", "version": "1.0.0"}],
                "last_scan_day": 2,
            }
        ],
        "releases": [{"package": "libz", "version": "1.0.0", "day": 2}],
        "advisories": [
            {
                "advisory_id": "A1",
                "package": "libz",
                "ranges": [{"introduced": "1.0.0", "fixed": "1.1.0"}],
                "severity": 80,
                "likelihood": 100,
                "published_day": 3,
                "exploited_day": None,
            }
        ],
        "exposures": [
            {
                "deployment_id": "d1",
                "advisory_id": "A1",
                "package": "libz",
                "version": "1.0.0",
                "opened_day": 3,
                "fix_by": 33,
            }
        ],
        "plans": [],
        "idempotency": [
            {
                "caller_id": "feed",
                "key": "s1-rel-key",
                "path": "/releases",
                "canonical_body": canon_s1,
                "status": 201,
                "response_body": resp_s1,
            }
        ],
    }
    doc_v1 = {
        "format": "exposure-stage1-export",
        "version": 1,
        "state": state_v1,
        "checksum": compute_export_checksum(state_v1, "exposure-stage1-v1:"),
    }

    assert c.request("POST", "/_test/import", json_body=doc_v1)[0] == 204

    # Retrying Stage 1 request under s1-rel-key replays EXACT Stage 1 response (before stale_time!)
    st, replay = c.request(
        "POST",
        "/releases",
        token="f-tok",
        idem_key="s1-rel-key",
        json_body={"package": "libz", "version": "1.0.0", "day": 2},
    )
    assert st == 201 and replay == {"release": {"package": "libz", "version": "1.0.0", "day": 2}}

    # Toggling omitted vs explicit "ecosystem": "plain" under same Idempotency-Key -> 409 idempotency_key_reuse!
    st, err = c.request(
        "POST",
        "/releases",
        token="f-tok",
        idem_key="s1-rel-key",
        json_body={"ecosystem": "plain", "package": "libz", "version": "1.0.0", "day": 2},
    )
    assert st == 409 and err["error"]["code"] == "idempotency_key_reuse"

    # Stage 2 request toggling omitted vs explicit "plain" on fresh key
    assert (
        c.request(
            "POST",
            "/releases",
            token="f-tok",
            idem_key="s2-toggle",
            json_body={"package": "libz", "version": "1.1.0", "day": 5},
        )[0]
        == 201
    )
    st, err = c.request(
        "POST",
        "/releases",
        token="f-tok",
        idem_key="s2-toggle",
        json_body={"ecosystem": "plain", "package": "libz", "version": "1.1.0", "day": 5},
    )
    assert st == 409 and err["error"]["code"] == "idempotency_key_reuse"

    # Tampered v1 or v2 import -> 422 without mutating state
    bad_v1 = json.loads(json.dumps(doc_v1))
    bad_v1["state"]["highest_accepted_day"] = 99
    assert c.request("POST", "/_test/import", json_body=bad_v1)[0] == 422
    st, exps = c.request("GET", "/exposures", token="o-tok")
    assert st == 200 and exps["exposures"][0]["ecosystem"] == "plain"

    # Stage 2 export -> SQLite reload -> Stage 2 import round-trip
    st, exp2 = c.request("GET", "/_test/export")
    assert st == 200 and exp2["format"] == "exposure-stage2-export" and exp2["version"] == 2
    svc.close()

    svc2 = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc2)
    assert c2.request("GET", "/_test/export")[1] == exp2
    svc2.close()


def test_concurrency_and_sqlite_reload_with_yanks_freezes(tmp_path: Path) -> None:
    db_path = str(tmp_path / "conc.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

    def worker(idx: int):
        if idx < 25:
            return c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="conc-wren",
                json_body={"ecosystem": "wren", "package": "libz", "version": "1.0.0", "day": 2},
            )
        return c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key=f"conc-heron-{idx}",
            json_body={"ecosystem": "heron", "package": "libz", "version": f"1.{idx}", "day": 2},
        )

    with ThreadPoolExecutor(max_workers=50) as pool:
        results = list(pool.map(worker, range(50)))
    assert all(st == 201 for st, _ in results)

    assert (
        c.request(
            "POST",
            "/yanks",
            token="feed tok #1",
            idem_key="conc-yank",
            json_body={"ecosystem": "heron", "package": "libz", "version": "1.25.0", "day": 3},
        )[0]
        == 200
    )
    assert (
        c.request(
            "POST",
            "/freezes",
            token="team-1 tok!",
            idem_key="conc-freeze",
            json_body={"deployment_id": "d1", "from": 5, "until": 7, "day": 3},
        )[0]
        == 201
    )

    st, exp_before = c.request("GET", "/_test/export")
    assert st == 200
    svc.close()

    svc_reloaded = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc_reloaded)
    assert c2.request("GET", "/_test/export")[1] == exp_before
    svc_reloaded.close()


def test_dashboard_html_and_playwright_desktop_mobile(tmp_path: Path) -> None:
    # Self-contained asset check: zero external URLs
    assert re.search(r"https?://|//cdn", DASHBOARD_HTML, re.IGNORECASE) is None

    db_path = str(tmp_path / "ui.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

    # Seed 55 exposures across ecosystems (55 heron + 2 wren, 1 exploited, 1 overdue, rest open)
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="ui-rel-h",
            json_body={"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 0},
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="ui-rel-w",
            json_body={"ecosystem": "wren", "package": "libw", "version": "1.0.0", "day": 0},
        )[0]
        == 201
    )
    for i in range(55):
        assert (
            c.request(
                "POST",
                "/advisories",
                token="feed tok #1",
                idem_key=f"ui-adv-h-{i}",
                json_body={
                    "advisory_id": f"AH-{i:02d}",
                    "ecosystem": "heron",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "2.0"}],
                    "severity": 95 if i == 0 else 50,
                    "likelihood": 100,
                    "day": 0,
                },
            )[0]
            == 201
        )
    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="ui-adv-w",
            json_body={
                "advisory_id": "AW-01",
                "ecosystem": "wren",
                "package": "libw",
                "ranges": [{"introduced": None, "fixed": "2.0.0"}],
                "severity": 95,
                "likelihood": 100,
                "day": 0,
            },
        )[0]
        == 201
    )
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="ui-scan-d1",
            json_body={
                "day": 0,
                "packages": [
                    {"ecosystem": "heron", "package": "libz", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "libw", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )
    # Advance to day 10 so severity 95 (fix_by 7) becomes overdue, and flag AW-01 exploited
    assert (
        c.request(
            "POST",
            "/advisories/AW-01/exploited",
            token="feed tok #1",
            idem_key="ui-exp-w",
            json_body={"day": 10},
        )[0]
        == 200
    )
    st, summary = c.request("GET", "/summary", token="ops tok #1")
    assert st == 200

    server, base_url = _start_http_server(svc)
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for viewport in ({"width": 1280, "height": 800}, {"width": 375, "height": 812}):
                ctx = browser.new_context(viewport=viewport)
                page = ctx.new_page()
                page.goto(f"{base_url}/dashboard")

                # Before dashboard-open succeeds: no summary-* or exposure-* visible
                assert not page.get_by_test_id("summary-day").is_visible()
                assert page.locator('[data-testid^="exposure-"]').count() == 0
                assert not page.get_by_test_id("dashboard-error").is_visible()

                # Invalid token -> error visible, still no fleet elements visible
                page.get_by_test_id("dashboard-token").fill("wrong-token")
                page.get_by_test_id("dashboard-open").click()
                page.get_by_test_id("dashboard-error").wait_for(state="visible")
                assert not page.get_by_test_id("summary-day").is_visible()

                # Valid ops token -> summary + first 50 exposures visible
                page.get_by_test_id("dashboard-token").fill("ops tok #1")
                page.get_by_test_id("dashboard-open").click()
                page.get_by_test_id("summary-day").wait_for(state="visible")
                assert not page.get_by_test_id("dashboard-error").is_visible()

                for field in ("day", "open_exposures", "overdue", "exploited_open", "risk"):
                    tid_name = f"summary-{field.replace('_', '-')}"
                    assert page.get_by_test_id(tid_name).inner_text().strip() == str(summary[field])

                rows = page.locator('[data-testid="exposures"] > *')
                assert rows.count() == 50
                assert page.get_by_test_id("exposure-d1/AH-00-package").inner_text().strip() == "heron libz"
                assert page.get_by_test_id("exposure-d1/AH-00-version").inner_text().strip() == "1.0.0"
                assert page.get_by_test_id("exposure-d1/AH-00-due").inner_text().strip() == "7"
                assert page.get_by_test_id("exposure-d1/AH-00-state").inner_text().strip() == "overdue"
                assert page.get_by_test_id("exposure-d1/AH-01-state").inner_text().strip() == "open"

                # Filter to wren -> AW-01 (exploited)
                page.get_by_test_id("exposures-ecosystem").select_option("wren")
                page.get_by_test_id("exposure-d1/AW-01").wait_for(state="visible")
                assert rows.count() == 1
                assert page.get_by_test_id("exposure-d1/AW-01-package").inner_text().strip() == "wren libw"
                assert page.get_by_test_id("exposure-d1/AW-01-state").inner_text().strip() == "exploited"

                # Refresh preserves token & active wren filter
                page.get_by_test_id("dashboard-refresh").click()
                page.wait_for_timeout(150)
                assert rows.count() == 1
                assert page.get_by_test_id("exposures-ecosystem").input_value() == "wren"

                # Filter to crane (empty) -> 0 direct children inside [data-testid="exposures"]
                page.get_by_test_id("exposures-ecosystem").select_option("crane")
                page.wait_for_timeout(150)
                assert rows.count() == 0

                # Filter back to "" (all) -> omits ecosystem query param, returns 50 rows
                page.get_by_test_id("exposures-ecosystem").select_option("")
                page.get_by_test_id("exposure-d1/AH-00").wait_for(state="visible")
                assert rows.count() == 50

                # Re-opening with a team token AFTER valid ops session MUST hide all fleet elements
                page.get_by_test_id("dashboard-token").fill("team-1 tok!")
                page.get_by_test_id("dashboard-open").click()
                page.get_by_test_id("dashboard-error").wait_for(state="visible")
                assert not page.get_by_test_id("summary-day").is_visible()
                assert page.locator('[data-testid^="exposure-"]').count() == 0

                # Check responsive layout: no horizontal overflow on desktop or mobile
                overflow = page.evaluate(
                    "document.documentElement.scrollWidth > window.innerWidth"
                )
                assert overflow is False
                ctx.close()
            browser.close()
    finally:
        server.shutdown()
        svc.close()


async def _asgi_call(
    asgi_app,
    method: str,
    path: str,
    *,
    query: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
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
    resp_headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in sent[0].get("headers", [])}
    resp_bytes = b"".join(m.get("body", b"") for m in sent[1:])
    return status, resp_headers, resp_bytes


def test_asgi_server_dashboard_and_lifespan(tmp_path: Path) -> None:
    db_path = str(tmp_path / "asgi.db")

    async def run():
        asgi = create_app(db_path=db_path, plan_fn=_stub_build_plan)
        st, hdrs, raw = await _asgi_call(asgi, "GET", "/dashboard")
        assert st == 200
        assert hdrs.get("content-type") == "text/html; charset=utf-8"
        assert b'data-testid="dashboard-token"' in raw

        st, _, raw = await _asgi_call(asgi, "GET", "/health")
        assert st == 200 and json.loads(raw) == {"status": "ok"}

    asyncio.run(run())
