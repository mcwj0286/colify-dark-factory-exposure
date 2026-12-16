"""Stage 4 Lane 1 conformance, bitemporal, late-scan, acceptance, migration, persistence, latency, and UI tests."""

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
    version_in_range,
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
    """Stage 3 Rule-3 & Rule-4 compliant stub policy for Lane 1 conformance tests."""
    if slots <= 0:
        return []
    release_requires = (history or {}).get("release_requires", {})
    req_by_key: dict[tuple[str, str, tuple], list[tuple[str, tuple]]] = {}
    for (eco, pkg, ver_s), reqs in release_requires.items():
        req_by_key[(eco, pkg, parse_version(eco, ver_s))] = [
            (r["package"], parse_range_tuple(eco, r["range"])) for r in reqs
        ]

    day_mod = day % 7

    def breaks_rule3(dep_id: str, dep_upgs: dict[tuple[str, str], str]) -> tuple | None:
        running = dict(deployments[dep_id]["packages"])
        moved = set(dep_upgs.keys())
        running.update(dep_upgs)
        for (eco, pkg), ver in running.items():
            vkey = parse_version(eco, ver)
            for req_pkg, wanted in req_by_key.get((eco, pkg, vkey), ()):
                req_key = (eco, req_pkg)
                if (eco, pkg) in moved or req_key in moved:
                    rv = running.get(req_key)
                    if rv is None or not version_in_range(parse_version(eco, rv), wanted):
                        return (eco, pkg), req_key, wanted
        return None

    def plan_cost(upgs: list[dict[str, str]]) -> int:
        return upgrade_slot_cost(upgs)

    selected: list[dict[str, str]] = []
    upgs_by_dep: dict[str, dict[tuple[str, str], str]] = {}

    def sorted_candidates() -> list[tuple[int, str, str, dict]]:
        rows = []
        for exp in open_exposures:
            if exp.get("accepted_until") is not None:
                continue
            dep_id = exp["deployment_id"]
            dep = deployments[dep_id]
            if day_mod not in dep["windows"]:
                continue
            if any(start <= day <= until for start, until in dep["freezes"]):
                continue
            adv = advisories[exp["advisory_id"]]
            w = exposure_weight(
                dep["criticality"],
                adv["severity"],
                adv["exploited_day"],
                exp["fix_by"],
                day,
            )
            rows.append((-w, dep_id, exp["advisory_id"], exp))
        rows.sort()
        return rows

    # Pass 1: greedy single-upgrade walk with restarts
    while True:
        added = False
        for _, dep_id, adv_id, exp in sorted_candidates():
            eco = exp["ecosystem"]
            pkg = exp["package"]
            if (eco, pkg) in upgs_by_dep.get(dep_id, {}):
                continue
            dep = deployments[dep_id]
            cur_ver = dep["packages"].get((eco, pkg))
            if cur_ver is None:
                continue
            cur_t = parse_version(eco, cur_ver)
            rngs = [parse_range_tuple(eco, r) for r in advisories[adv_id]["ranges"]]
            for rel_ver in releases.get((eco, pkg), []):
                rel_t = parse_version(eco, rel_ver)
                if rel_t <= cur_t or version_in_ranges(rel_t, rngs):
                    continue
                trial_dep = {**upgs_by_dep.get(dep_id, {}), (eco, pkg): rel_ver}
                if breaks_rule3(dep_id, trial_dep) is not None:
                    continue
                trial_upg = {
                    "deployment_id": dep_id,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": rel_ver,
                }
                if plan_cost(selected + [trial_upg]) <= slots:
                    selected.append(trial_upg)
                    upgs_by_dep.setdefault(dep_id, {})[(eco, pkg)] = rel_ver
                    added = True
                    break
            if added:
                break
        if not added:
            # Pass 2: multi-hop bundle fallback (fewest upgrades)
            bundle_added = False
            for _, dep_id, adv_id, exp in sorted_candidates():
                eco = exp["ecosystem"]
                pkg = exp["package"]
                if (eco, pkg) in upgs_by_dep.get(dep_id, {}):
                    continue
                dep = deployments[dep_id]
                cur_ver = dep["packages"].get((eco, pkg))
                if cur_ver is None:
                    continue
                cur_t = parse_version(eco, cur_ver)
                rngs = [parse_range_tuple(eco, r) for r in advisories[adv_id]["ranges"]]
                targets = [
                    rel_ver
                    for rel_ver in releases.get((eco, pkg), [])
                    if parse_version(eco, rel_ver) > cur_t
                    and not version_in_ranges(parse_version(eco, rel_ver), rngs)
                ]
                if not targets:
                    continue

                base_dep = dict(upgs_by_dep.get(dep_id, {}))
                running = dep["packages"]
                seen: set = set()
                best: dict[tuple[str, str], str] | None = None

                def search(chosen: dict[tuple[str, str], str]) -> None:
                    nonlocal best
                    if best is not None and len(chosen) >= len(best):
                        return
                    sk = frozenset(chosen.items())
                    if sk in seen:
                        return
                    seen.add(sk)
                    extra_upgs = [
                        {
                            "deployment_id": dep_id,
                            "ecosystem": k[0],
                            "package": k[1],
                            "version": v,
                        }
                        for k, v in chosen.items()
                    ]
                    if plan_cost(selected + extra_upgs) > slots:
                        return
                    prob = breaks_rule3(dep_id, {**base_dep, **chosen})
                    if prob is None:
                        best = dict(chosen)
                        return
                    holder_k, req_k, wanted = prob
                    opts: list[tuple[tuple[str, str], str]] = []
                    for cand_k, need_range in ((req_k, wanted), (holder_k, None)):
                        if cand_k in chosen or cand_k in base_dep or cand_k not in running:
                            continue
                        ct = parse_version(cand_k[0], running[cand_k])
                        for rv in releases.get(cand_k, []):
                            rt = parse_version(cand_k[0], rv)
                            if rt > ct and (need_range is None or version_in_range(rt, need_range)):
                                opts.append((cand_k, rv))
                    for ck, cv in opts:
                        search({**chosen, ck: cv})

                for tv in targets:
                    search({(eco, pkg): tv})
                if best is not None:
                    for (k_eco, k_pkg), kv in best.items():
                        selected.append(
                            {
                                "deployment_id": dep_id,
                                "ecosystem": k_eco,
                                "package": k_pkg,
                                "version": kv,
                            }
                        )
                        upgs_by_dep.setdefault(dep_id, {})[(k_eco, k_pkg)] = kv
                    bundle_added = True
                    break
            if not bundle_added:
                break
    return selected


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
    for eco in ECOSYSTEMS:
        with pytest.raises(ValueError):
            parse_version(eco, "1.0.0\n")
        with pytest.raises(ValueError):
            parse_version(eco, "1.0.\u0660")
        with pytest.raises(ValueError):
            parse_version(eco, "1." + "0." * 31 + "0")

    assert parse_version("plain", "1.9.0") < parse_version("plain", "1.10.0")
    with pytest.raises(ValueError):
        parse_version("plain", "01.0.0")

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
    with pytest.raises(ValueError):
        parse_version("wren", "1.0.0-01")

    heron_ordered = ["1.0.dev0", "1.0a1", "1.0b1", "1.0rc1", "1.0", "1.0.post1", "9.0", "1!0.1"]
    for a, b in zip(heron_ordered, heron_ordered[1:]):
        assert parse_version("heron", a) < parse_version("heron", b)
    assert parse_version("heron", "2") == parse_version("heron", "0!2.0.0")

    assert parse_version("crane", "1.0~") < parse_version("crane", "1.0")
    assert parse_version("crane", "1.0a") < parse_version("crane", "1.0.")
    assert parse_version("crane", "1.0.") < parse_version("crane", "1.0+")
    assert parse_version("crane", "9.9") < parse_version("crane", "1:0.1")


def test_ecosystems_equivalence_spelling_and_query_precedence(env) -> None:
    _, c, _ = env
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

    st, rel = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="rel-h1",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.0", "day": 1},
    )
    assert st == 201 and rel == {
        "release": {
            "ecosystem": "heron",
            "package": "libz",
            "version": "2.0",
            "day": 1,
            "requires": [],
        }
    }
    st, err = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="rel-h1-eq",
        json_body={"ecosystem": "heron", "package": "libz", "version": "2.0.0", "day": 1},
    )
    assert st == 409 and err["error"]["code"] == "already_released"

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
        assert (
            c.request("POST", "/advisories", token="feed tok #1", idem_key=f"adv-{aid}", json_body=body)[0]
            == 201
        )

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

    # GET /exposures?ecosystem= invalid -> 422 BEFORE deployment_id 404 lookup
    st, err = c.request(
        "GET", "/exposures", token="ops tok #1", query="ecosystem=pip&deployment_id=missing"
    )
    assert st == 422 and err["error"]["code"] == "validation_failed"

    st, page = c.request("GET", "/exposures", token="team-1 tok!", query="ecosystem=heron&limit=1")
    assert st == 200 and len(page["exposures"]) == 1 and page["has_more"] is False
    assert page["exposures"][0]["via"] == ["libz"]


def test_release_requires_validation_and_persistence(env) -> None:
    svc, c, db_path = env

    # Valid release with requires targeting not-yet-released package
    reqs = [
        {"package": f"dep-{i}", "range": {"introduced": "1.0.0", "fixed": "2.0.0"}}
        for i in range(10)
    ]
    st, rel = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="req-10",
        json_body={
            "ecosystem": "wren",
            "package": "app",
            "version": "1.0.0",
            "day": 1,
            "requires": reqs,
        },
    )
    assert st == 201 and rel["release"]["requires"] == reqs

    # Explicit empty requires
    st, rel0 = c.request(
        "POST",
        "/releases",
        token="feed tok #1",
        idem_key="req-0",
        json_body={
            "ecosystem": "wren",
            "package": "app",
            "version": "1.0.1",
            "day": 1,
            "requires": [],
        },
    )
    assert st == 201 and rel0["release"]["requires"] == []

    # Invalid requires cases -> 422
    bad_payloads = [
        # > 10 requirements
        {
            "ecosystem": "wren",
            "package": "app",
            "version": "1.1.0",
            "day": 1,
            "requires": [
                {"package": f"dep-{i}", "range": {"introduced": None, "fixed": None}}
                for i in range(11)
            ],
        },
        # self requirement
        {
            "ecosystem": "wren",
            "package": "app",
            "version": "1.1.0",
            "day": 1,
            "requires": [{"package": "app", "range": {"introduced": None, "fixed": None}}],
        },
        # duplicate target package
        {
            "ecosystem": "wren",
            "package": "app",
            "version": "1.1.0",
            "day": 1,
            "requires": [
                {"package": "libz", "range": {"introduced": "1.0.0", "fixed": None}},
                {"package": "libz", "range": {"introduced": None, "fixed": "2.0.0"}},
            ],
        },
        # invalid range (introduced >= fixed in heron equivalence)
        {
            "ecosystem": "heron",
            "package": "app",
            "version": "1.0",
            "day": 1,
            "requires": [{"package": "libz", "range": {"introduced": "2.0", "fixed": "2.0.0"}}],
        },
        # extra key in require item
        {
            "ecosystem": "wren",
            "package": "app",
            "version": "1.1.0",
            "day": 1,
            "requires": [
                {"package": "libz", "range": {"introduced": None, "fixed": None}, "extra": 1}
            ],
        },
    ]
    for idx, payload in enumerate(bad_payloads):
        st, err = c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key=f"bad-req-{idx}",
            json_body=payload,
        )
        assert st == 422 and err["error"]["code"] == "validation_failed"

    # Persistence check across reload
    st, exported = c.request("GET", "/_test/export")
    assert st == 200
    svc.close()
    svc2 = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc2)
    assert c2.request("GET", "/_test/export")[1] == exported
    svc2.close()


def test_via_top_level_cycles_yanked_and_unsatisfied_ranges(env) -> None:
    _, c, _ = env
    # Build graph in wren:
    # - api 1.0.0 requires mid >= 2.0.0 (unsatisfied when mid=1.0.0 runs!), will be YANKED
    # - worker 1.0.0 requires mid, missing-pkg (missing-pkg not installed -> ignored)
    # - mid 1.0.0 requires leaf
    # - cyc-a 1.0.0 requires cyc-b; cyc-b 1.0.0 requires cyc-a (pure cycle -> via=[])
    # - reach-top 1.0.0 requires cyc-r1; cyc-r1 <-> cyc-r2 (cycle reachable from reach-top!)
    # - solo 1.0.0 (top-level self)
    releases = [
        ("leaf", "1.0.0", []),
        ("mid", "1.0.0", [{"package": "leaf", "range": {"introduced": None, "fixed": None}}]),
        (
            "api",
            "1.0.0",
            [{"package": "mid", "range": {"introduced": "2.0.0", "fixed": None}}],
        ),
        (
            "worker",
            "1.0.0",
            [
                {"package": "mid", "range": {"introduced": None, "fixed": None}},
                {"package": "not-installed", "range": {"introduced": None, "fixed": None}},
            ],
        ),
        ("cyc-a", "1.0.0", [{"package": "cyc-b", "range": {"introduced": None, "fixed": None}}]),
        ("cyc-b", "1.0.0", [{"package": "cyc-a", "range": {"introduced": None, "fixed": None}}]),
        ("cyc-r1", "1.0.0", [{"package": "cyc-r2", "range": {"introduced": None, "fixed": None}}]),
        ("cyc-r2", "1.0.0", [{"package": "cyc-r1", "range": {"introduced": None, "fixed": None}}]),
        ("reach-top", "1.0.0", [{"package": "cyc-r1", "range": {"introduced": None, "fixed": None}}]),
        ("solo", "1.0.0", []),
    ]
    for pkg, ver, reqs in releases:
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key=f"rel-{pkg}-{ver}",
                json_body={
                    "ecosystem": "wren",
                    "package": pkg,
                    "version": ver,
                    "day": 1,
                    "requires": reqs,
                },
            )[0]
            == 201
        )

    # Yank api 1.0.0; running a yanked release still resolves via!
    assert (
        c.request(
            "POST",
            "/yanks",
            token="feed tok #1",
            idem_key="ynk-api",
            json_body={"ecosystem": "wren", "package": "api", "version": "1.0.0", "day": 1},
        )[0]
        == 200
    )

    for idx, pkg in enumerate(("leaf", "mid", "cyc-a", "cyc-r2", "solo")):
        assert (
            c.request(
                "POST",
                "/advisories",
                token="feed tok #1",
                idem_key=f"adv-{pkg}",
                json_body={
                    "advisory_id": f"A-{idx}-{pkg}",
                    "ecosystem": "wren",
                    "package": pkg,
                    "ranges": [{"introduced": None, "fixed": "2.0.0"}],
                    "severity": 60,
                    "likelihood": 100,
                    "day": 1,
                },
            )[0]
            == 201
        )

    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="scan-via",
            json_body={
                "day": 2,
                "packages": [
                    {"ecosystem": "wren", "package": pkg, "version": "1.0.0"}
                    for pkg, _, _ in releases
                ],
            },
        )[0]
        == 200
    )

    st, res = c.request("GET", "/exposures", token="ops tok #1")
    assert st == 200
    by_pkg = {row["package"]: row["via"] for row in res["exposures"]}
    assert by_pkg["leaf"] == ["api", "worker"]
    assert by_pkg["mid"] == ["api", "worker"]
    assert by_pkg["cyc-a"] == []
    assert by_pkg["cyc-r2"] == ["reach-top"]
    assert by_pkg["solo"] == ["solo"]


def test_plan_rules_3_4_and_frozen_history_contract(tmp_path: Path) -> None:
    captured: list[dict] = []

    def recording_stub(day, slots, deployments, releases, advisories, open_exposures, history):
        captured.append(
            {
                "day": day,
                "open_exposures": open_exposures,
                "history": history,
            }
        )
        return _stub_build_plan(
            day, slots, deployments, releases, advisories, open_exposures, history
        )

    svc = ExposureService(db_path=str(tmp_path / "plan.db"), plan_fn=recording_stub)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

    # Classic bundle from Stage 3 spec:
    # d1 (windows [5, 1]) runs libz 1.0.0, api 1.0.0, worker 1.0.0, plus unrelated broken pair u1->u2!
    # Day 5 % 7 == 5 (d1 is in window)
    spec_releases = [
        ("libz", "1.0.0", []),
        ("libz", "1.1.0", []),
        ("libz", "2.0.0", []),
        ("api", "1.0.0", [{"package": "libz", "range": {"introduced": None, "fixed": "1.1.0"}}]),
        ("api", "2.0.0", [{"package": "libz", "range": {"introduced": "1.1.0", "fixed": None}}]),
        ("worker", "1.0.0", [{"package": "libz", "range": {"introduced": None, "fixed": "1.1.0"}}]),
        ("worker", "2.0.0", [{"package": "libz", "range": {"introduced": "1.1.0", "fixed": "2.0.0"}}]),
        # Unrelated broken unmoved pair: u1 1.0.0 requires u2 >= 2.0.0, u2 is 1.0.0
        ("u1", "1.0.0", [{"package": "u2", "range": {"introduced": "2.0.0", "fixed": None}}]),
        ("u2", "1.0.0", []),
        # Solo closable package: s1 1.0.0 -> 1.1.0
        ("s1", "1.0.0", []),
        ("s1", "1.1.0", []),
        # Missing requirement target test: m1 1.1.0 requires missing-dep
        ("m1", "1.0.0", []),
        ("m1", "1.1.0", [{"package": "missing-dep", "range": {"introduced": None, "fixed": None}}]),
    ]
    for pkg, ver, reqs in spec_releases:
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key=f"r-{pkg}-{ver}",
                json_body={
                    "ecosystem": "wren",
                    "package": pkg,
                    "version": ver,
                    "day": 0,
                    "requires": reqs,
                },
            )[0]
            == 201
        )
    # Yank m1 1.0.0 AFTER releasing; verify history["release_requires"] STILL includes yanked m1 1.0.0 and api 1.0.0!
    assert (
        c.request(
            "POST",
            "/yanks",
            token="feed tok #1",
            idem_key="ynk-m1",
            json_body={"ecosystem": "wren", "package": "m1", "version": "1.0.0", "day": 1},
        )[0]
        == 200
    )

    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="adv-libz",
            json_body={
                "advisory_id": "A-LIBZ",
                "ecosystem": "wren",
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": "1.1.0"}],
                "severity": 95,
                "likelihood": 900,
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
            idem_key="adv-s1",
            json_body={
                "advisory_id": "A-S1",
                "ecosystem": "wren",
                "package": "s1",
                "ranges": [{"introduced": None, "fixed": "1.1.0"}],
                "severity": 50,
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
            idem_key="adv-m1",
            json_body={
                "advisory_id": "A-M1",
                "ecosystem": "wren",
                "package": "m1",
                "ranges": [{"introduced": None, "fixed": "1.1.0"}],
                "severity": 99,
                "likelihood": 100,
                "day": 1,
            },
        )[0]
        == 201
    )

    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1",
            json_body={
                "day": 2,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "api", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "worker", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "u1", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "u2", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "s1", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "m1", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )

    # Plan on day 5 (window 5) with slots=2:
    # - A-M1 cannot close (m1 1.1.0 requires missing-dep!)
    # - A-LIBZ needs 3 slots (libz 1.1.0 + api 2.0.0 + worker 2.0.0) -> doesn't fit in 2 slots!
    # - A-S1 closes in 1 slot (unrelated broken u1->u2 does NOT block s1!)
    st, p5 = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="plan-5",
        json_body={"day": 5, "slots": 2},
    )
    assert st == 201
    assert p5["plan"]["upgrades"] == [
        {"deployment_id": "d1", "ecosystem": "wren", "package": "s1", "version": "1.1.0"}
    ]
    assert ("wren", "m1", "1.0.0") in captured[0]["history"]["release_requires"]
    assert all("via" in exp for exp in captured[0]["open_exposures"])

    # Scan d1 back with s1=1.1.0, then plan on day 12 (12%7=5) with slots=3 -> must close A-LIBZ bundle!
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-after-s1",
            json_body={
                "day": 6,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "api", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "worker", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "s1", "version": "1.1.0"},
                ],
            },
        )[0]
        == 200
    )
    st, p12 = c.request(
        "POST",
        "/plans",
        token="ops tok #1",
        idem_key="plan-12",
        json_body={"day": 12, "slots": 3},
    )
    assert st == 201
    assert {
        (u["package"], u["version"]) for u in p12["plan"]["upgrades"]
    } == {("libz", "1.1.0"), ("api", "2.0.0"), ("worker", "2.0.0")}

    # Directly verify _verify_plan_rules_3_and_4 rejects Rule 3 and Rule 4 violations!
    with pytest.raises(RuntimeError, match="Rule 3"):
        svc._verify_plan_rules_3_and_4(
            19,
            3,
            [{"deployment_id": "d1", "ecosystem": "wren", "package": "libz", "version": "1.1.0"}],
        )
    with pytest.raises(RuntimeError, match="Rule 4"):
        svc._verify_plan_rules_3_and_4(19, 3, [])

    # Shared non-plain slot Rule 4 test: when d2 shares wren/libz@1.1.0 + wren/api@2.0.0 + wren/worker@2.0.0
    # with d1 in the same window, 3 slots can close BOTH deployments via slot sharing.
    assert (
        c.request(
            "POST",
            "/deployments/d2/changes",
            token="ops tok #1",
            idem_key="chg-d2-w5",
            json_body={"day": 12, "windows": [5]},
        )[0]
        == 200
    )
    assert (
        c.request(
            "POST",
            "/deployments/d2/scans",
            token="scan tok #1",
            idem_key="sc-d2-share",
            json_body={
                "day": 12,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "api", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "worker", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )
    # Shared non-plain slot Rule 4 test: with slots=4, d1's 3 upgrades take cost=3 < 4 slots,
    # and d2's matching bundle shares those exact 3 slots (cost stays 3 <= 4), so skipping d2 violates Rule 4!
    with pytest.raises(RuntimeError, match="Rule 4"):
        svc._verify_plan_rules_3_and_4(
            19,
            4,
            [
                {"deployment_id": "d1", "ecosystem": "wren", "package": "libz", "version": "1.1.0"},
                {"deployment_id": "d1", "ecosystem": "wren", "package": "api", "version": "2.0.0"},
                {"deployment_id": "d1", "ecosystem": "wren", "package": "worker", "version": "2.0.0"},
            ],
        )
    res = svc._verify_plan_rules_3_and_4(
        19,
        3,
        [
            {"deployment_id": "d1", "ecosystem": "wren", "package": "libz", "version": "1.1.0"},
            {"deployment_id": "d1", "ecosystem": "wren", "package": "api", "version": "2.0.0"},
            {"deployment_id": "d1", "ecosystem": "wren", "package": "worker", "version": "2.0.0"},
            {"deployment_id": "d2", "ecosystem": "wren", "package": "libz", "version": "1.1.0"},
            {"deployment_id": "d2", "ecosystem": "wren", "package": "api", "version": "2.0.0"},
            {"deployment_id": "d2", "ecosystem": "wren", "package": "worker", "version": "2.0.0"},
        ],
    )
    assert len(res) == 6
    svc.close()


def test_as_of_validation_precedence_and_temporal_w1(tmp_path: Path) -> None:
    db_path = str(tmp_path / "hist.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

    # Day 0: release v1, v2, v3, v_fixed and top-level caller app
    for pkg, ver, reqs in (
        ("libz", "1.0.0", []),
        ("libz", "1.1.0", []),
        ("libz", "1.2.0", []),
        ("libz", "2.0.0", []),
        ("app", "1.0.0", [{"package": "libz", "range": {"introduced": None, "fixed": None}}]),
    ):
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key=f"rel-{pkg}-{ver}",
                json_body={
                    "ecosystem": "wren",
                    "package": pkg,
                    "version": ver,
                    "day": 0,
                    "requires": reqs,
                },
            )[0]
            == 201
        )
    # Day 0: advisory A1 (severity 95 -> fix_by = opened_day + 7)
    assert (
        c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="adv-1",
            json_body={
                "advisory_id": "A1",
                "ecosystem": "wren",
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": "2.0.0"}],
                "severity": 95,
                "likelihood": 100,
                "day": 0,
            },
        )[0]
        == 201
    )

    # Day 1: scan d1 running app 1.0.0 + libz 1.0.0 -> opens A1 (opened_day=1, fix_by=8)
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-1",
            json_body={
                "day": 1,
                "packages": [
                    {"ecosystem": "wren", "package": "app", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )

    # Day 4: change d1 criticality 3 -> 5
    assert (
        c.request(
            "POST",
            "/deployments/d1/changes",
            token="ops tok #1",
            idem_key="chg-4",
            json_body={"day": 4, "criticality": 5},
        )[0]
        == 200
    )

    # Day 5 (W1): multiple scans on same day 5!
    # Scan 5a: cross-day version update 1.0.0 -> 1.1.0 (must close [1, 5) and open [5, None))
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-5a",
            json_body={
                "day": 5,
                "packages": [
                    {"ecosystem": "wren", "package": "app", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "libz", "version": "1.1.0"},
                ],
            },
        )[0]
        == 200
    )
    # Scan 5b: same-day version update 1.1.0 -> 1.2.0
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-5b",
            json_body={
                "day": 5,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "1.2.0"},
                ],
            },
        )[0]
        == 200
    )
    # Scan 5c: same-day close (libz -> 2.0.0), must pop [5, None) WITHOUT touching [1, 5)!
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-5c",
            json_body={
                "day": 5,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "2.0.0"},
                ],
            },
        )[0]
        == 200
    )

    # Day 6: reopen A1 with libz 1.0.0 (opened_day=6, fix_by=13), and flag exploited on day 10
    assert (
        c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="sc-d1-6",
            json_body={
                "day": 6,
                "packages": [
                    {"ecosystem": "wren", "package": "libz", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )
    assert (
        c.request(
            "POST",
            "/advisories/A1/exploited",
            token="feed tok #1",
            idem_key="exp-10",
            json_body={"day": 10},
        )[0]
        == 200
    )

    # Verify as_of reads at days 0, 1, 3, 4, 5, 6, 10
    assert c.request("GET", "/exposures", token="ops tok #1", query="as_of=0")[1]["exposures"] == []
    d0_dep = c.request("GET", "/deployments/d1", token="ops tok #1", query="as_of=0")[1]["deployment"]
    assert d0_dep["criticality"] == 3 and d0_dep["last_scan_day"] is None and d0_dep["packages"] == []

    e3 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=3")[1]["exposures"]
    assert len(e3) == 1
    assert e3[0]["version"] == "1.0.0"
    assert e3[0]["via"] == ["app"]
    assert e3[0]["opened_day"] == 1
    assert e3[0]["exploited"] is False
    assert e3[0]["overdue"] is False

    # Day 5 closed -> empty at as_of=5, while as_of=4 STILL has 1.0.0!
    e4 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=4")[1]["exposures"]
    assert len(e4) == 1 and e4[0]["version"] == "1.0.0"
    assert c.request("GET", "/exposures", token="ops tok #1", query="as_of=5")[1]["exposures"] == []

    # Summary checks across days:
    s3 = c.request("GET", "/summary", token="ops tok #1", query="as_of=3")[1]
    assert s3 == {"day": 3, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 3 * 95}
    s4 = c.request("GET", "/summary", token="ops tok #1", query="as_of=4")[1]
    assert s4 == {"day": 4, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 5 * 95}
    s5 = c.request("GET", "/summary", token="ops tok #1", query="as_of=5")[1]
    assert s5 == {"day": 5, "open_exposures": 0, "overdue": 0, "exploited_open": 0, "risk": 0}
    s6 = c.request("GET", "/summary", token="ops tok #1", query="as_of=6")[1]
    assert s6 == {"day": 6, "open_exposures": 1, "overdue": 0, "exploited_open": 0, "risk": 5 * 95}
    s10 = c.request("GET", "/summary", token="ops tok #1", query="as_of=10")[1]
    assert s10 == {"day": 10, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 5 * 95 * 10}

    # Precedence & validation checks
    for bad_q in ("as_of=", "as_of=-1", "as_of=+1", "as_of=\u0661", "as_of=11", "as_of=1&as_of=2", "foo=1"):
        assert c.request("GET", "/exposures", token="ops tok #1", query=f"deployment_id=missing&{bad_q}")[0] == 422
        assert c.request("GET", "/deployments/missing", token="ops tok #1", query=bad_q)[0] == 404
        assert c.request("GET", "/deployments/d2", token="team-1 tok!", query=bad_q)[0] == 404
        assert c.request("GET", "/deployments/d1", token="bad", query=bad_q)[0] == 401
        assert c.request("GET", "/deployments/d1", token="team-1 tok!", query=bad_q)[0] == 422
        assert c.request("GET", "/summary", token="team-1 tok!", query=bad_q)[0] == 403
        assert c.request("GET", "/summary", token="ops tok #1", query=bad_q)[0] == 422

    # SQLite reload preserves all temporal history
    svc.close()
    svc2 = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc2)
    assert c2.request("GET", "/summary", token="ops tok #1", query="as_of=4")[1] == s4
    assert c2.request("GET", "/summary", token="ops tok #1", query="as_of=5")[1] == s5
    assert c2.request("GET", "/exposures", token="ops tok #1", query="as_of=3")[1]["exposures"] == e3
    svc2.close()


def test_v1_v2_v3_export_import_w2(tmp_path: Path) -> None:
    db_path = str(tmp_path / "imp.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)

    # Stage 2 export with highest_accepted_day=10, d1 last_scan_day=6, d2 last_scan_day=None
    req_s2 = {"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 4}
    canon_s2 = json.dumps(req_s2, sort_keys=True, separators=(",", ":"))
    resp_s2 = json.dumps(
        {"release": {"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 4}},
        separators=(",", ":"),
    )
    state_v2 = {
        "highest_accepted_day": 10,
        "teams": [{"team_id": "t1", "token": "t1-tok"}],
        "role_tokens": {"feed": "f-tok", "scanner": "s-tok", "ops": "o-tok"},
        "used_tokens": ["f-tok", "o-tok", "s-tok", "t1-tok"],
        "deployments": [
            {
                "deployment_id": "d1",
                "team_id": "t1",
                "criticality": 3,
                "windows": [0, 3],
                "packages": [{"ecosystem": "heron", "package": "libz", "version": "1.0"}],
                "last_scan_day": 6,
            },
            {
                "deployment_id": "d2",
                "team_id": "t1",
                "criticality": 2,
                "windows": [1],
                "packages": [],
                "last_scan_day": None,
            },
        ],
        "releases": [{"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 4}],
        "yanks": [],
        "freezes": [],
        "advisories": [
            {
                "advisory_id": "A1",
                "ecosystem": "heron",
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": "2.0"}],
                "severity": 80,
                "likelihood": 100,
                "published_day": 5,
                "exploited_day": None,
            }
        ],
        "exposures": [
            {
                "deployment_id": "d1",
                "advisory_id": "A1",
                "ecosystem": "heron",
                "package": "libz",
                "version": "1.0",
                "opened_day": 6,
                "fix_by": 36,
            }
        ],
        "plans": [],
        "idempotency": [
            {
                "caller_id": "feed",
                "key": "s2-rel-key",
                "path": "/releases",
                "canonical_body": canon_s2,
                "status": 201,
                "response_body": resp_s2,
            }
        ],
    }
    doc_v2 = {
        "format": "exposure-stage2-export",
        "version": 2,
        "state": state_v2,
        "checksum": compute_export_checksum(state_v2, "exposure-stage2-v2:"),
    }
    assert c.request("POST", "/_test/import", json_body=doc_v2)[0] == 204

    # Pre-export idempotency replays exact Stage 2 response body (without "requires")!
    st, replay = c.request(
        "POST",
        "/releases",
        token="f-tok",
        idem_key="s2-rel-key",
        json_body=req_s2,
    )
    assert st == 201 and replay == json.loads(resp_s2)

    # as_of < 10 -> 422; as_of == 10 -> 200
    assert c.request("GET", "/summary", token="o-tok", query="as_of=9")[0] == 422
    assert c.request("GET", "/exposures", token="o-tok", query="as_of=9")[0] == 422
    assert c.request("GET", "/deployments/d1", token="o-tok", query="as_of=9")[0] == 422

    # W2: last_scan_day preserved at 6 (not 10!) for d1, and null for d2!
    d1_10 = c.request("GET", "/deployments/d1", token="o-tok", query="as_of=10")[1]["deployment"]
    assert d1_10["last_scan_day"] == 6
    d2_10 = c.request("GET", "/deployments/d2", token="o-tok", query="as_of=10")[1]["deployment"]
    assert d2_10["last_scan_day"] is None and d2_10["packages"] == []

    # Tampered v4 import -> 422 changing nothing
    st, exp4 = c.request("GET", "/_test/export")
    assert st == 200 and exp4["format"] == "exposure-stage4-export" and exp4["version"] == 4
    bad_exp4 = json.loads(json.dumps(exp4))
    bad_exp4["state"]["min_as_of_day"] = 0
    assert c.request("POST", "/_test/import", json_body=bad_exp4)[0] == 422
    assert c.request("GET", "/summary", token="o-tok", query="as_of=9")[0] == 422

    # Re-import valid v4 export -> works & preserves min_as_of_day=10
    assert c.request("POST", "/_test/import", json_body=exp4)[0] == 204
    assert c.request("GET", "/summary", token="o-tok", query="as_of=10")[0] == 200

    # Stage 1 export (v1) -> import into Stage 3
    req_s1 = {"package": "libz", "version": "1.0.0", "day": 2}
    canon_s1 = json.dumps(req_s1, sort_keys=True, separators=(",", ":"))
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
    st, r_s1 = c.request("POST", "/releases", token="f-tok", idem_key="s1-rel-key", json_body=req_s1)
    assert st == 201 and r_s1 == json.loads(resp_s1)
    assert c.request("GET", "/summary", token="o-tok", query="as_of=4")[0] == 422
    assert c.request("GET", "/deployments/d1", token="o-tok", query="as_of=5")[1]["deployment"]["last_scan_day"] == 2
    assert c.request("GET", "/exposures", token="o-tok", query="as_of=5")[1]["exposures"][0]["via"] == ["libz"]
    svc.close()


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

    st, exp_before = c.request("GET", "/_test/export")
    assert st == 200
    svc.close()

    svc_reloaded = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c2 = Client(svc_reloaded)
    assert c2.request("GET", "/_test/export")[1] == exp_before
    svc_reloaded.close()


def test_dashboard_html_and_playwright_desktop_mobile(tmp_path: Path) -> None:
    assert re.search(r"https?://|//cdn", DASHBOARD_HTML, re.IGNORECASE) is None

    db_path = str(tmp_path / "ui.db")
    svc = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204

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
    assert (
        c.request(
            "POST",
            "/releases",
            token="feed tok #1",
            idem_key="ui-rel-w-api",
            json_body={
                "ecosystem": "wren",
                "package": "api",
                "version": "1.0.0",
                "day": 0,
                "requires": [{"package": "libw", "range": {"introduced": None, "fixed": None}}],
            },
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
                    {"ecosystem": "wren", "package": "api", "version": "1.0.0"},
                    {"ecosystem": "wren", "package": "libw", "version": "1.0.0"},
                ],
            },
        )[0]
        == 200
    )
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
    assert (
        c.request(
            "POST",
            "/acceptances",
            token="team-1 tok!",
            idem_key="ui-acc-h1",
            json_body={"deployment_id": "d1", "advisory_id": "AH-01", "until": 20, "day": 10},
        )[0]
        == 201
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

                assert not page.get_by_test_id("summary-day").is_visible()
                assert page.locator('[data-testid^="exposure-"]').count() == 0
                assert not page.get_by_test_id("dashboard-error").is_visible()

                page.get_by_test_id("dashboard-token").fill("wrong-token")
                page.get_by_test_id("dashboard-open").click()
                page.get_by_test_id("dashboard-error").wait_for(state="visible")
                assert not page.get_by_test_id("summary-day").is_visible()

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
                assert page.get_by_test_id("exposure-d1/AH-01-accepted").inner_text().strip() == "d20"

                page.get_by_test_id("exposures-ecosystem").select_option("wren")
                page.get_by_test_id("exposure-d1/AW-01").wait_for(state="visible")
                assert rows.count() == 1
                assert page.get_by_test_id("exposure-d1/AW-01-package").inner_text().strip() == "wren libw"
                assert page.get_by_test_id("exposure-d1/AW-01-via").inner_text().strip() == "api"
                assert page.get_by_test_id("exposure-d1/AW-01-state").inner_text().strip() == "exploited"

                page.get_by_test_id("dashboard-refresh").click()
                page.wait_for_timeout(150)
                assert rows.count() == 1
                assert page.get_by_test_id("exposures-ecosystem").input_value() == "wren"

                # Historical as_of day 5 view via dashboard
                page.get_by_test_id("dashboard-as-of").fill("5")
                page.get_by_test_id("dashboard-refresh").click()
                page.wait_for_timeout(150)
                assert page.get_by_test_id("summary-day").inner_text().strip() == "5"
                assert page.get_by_test_id("exposure-d1/AW-01-state").inner_text().strip() == "open"

                # Bitemporal as_of=5 & known=10 via dashboard
                page.get_by_test_id("dashboard-known").fill("10")
                page.get_by_test_id("dashboard-refresh").click()
                page.wait_for_timeout(150)
                assert page.get_by_test_id("summary-day").inner_text().strip() == "5"

                # Reset as_of and known to live
                page.get_by_test_id("dashboard-as-of").fill("")
                page.get_by_test_id("dashboard-known").fill("")
                page.get_by_test_id("exposures-ecosystem").select_option("")
                page.get_by_test_id("dashboard-refresh").click()
                page.get_by_test_id("exposure-d1/AH-00").wait_for(state="visible")
                assert rows.count() == 50

                page.get_by_test_id("dashboard-token").fill("team-1 tok!")
                page.get_by_test_id("dashboard-open").click()
                page.get_by_test_id("dashboard-error").wait_for(state="visible")
                assert not page.get_by_test_id("summary-day").is_visible()
                assert page.locator('[data-testid^="exposure-"]').count() == 0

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


# ----------------------------------------------------------------------
# Stage 4 Conformance, Bitemporal, Migration, Persistence & Latency Tests
# ----------------------------------------------------------------------


def _setup_basic_s4(tmp_path: Path, name: str = "s4.db") -> tuple[ExposureService, Client]:
    svc = ExposureService(db_path=str(tmp_path / name), plan_fn=_stub_build_plan)
    c = Client(svc)
    assert c.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204
    return svc, c


def test_amendments_and_withdrawals_contract_and_precedence(tmp_path: Path) -> None:
    svc, c = _setup_basic_s4(tmp_path, "amend.db")
    try:
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="r1",
                json_body={"ecosystem": "heron", "package": "libz", "version": "1.0", "day": 0},
            )[0]
            == 201
        )
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="r2",
                json_body={"ecosystem": "heron", "package": "libz", "version": "1.1", "day": 0},
            )[0]
            == 201
        )
        st, adv_resp = c.request(
            "POST",
            "/advisories",
            token="feed tok #1",
            idem_key="a1",
            json_body={
                "advisory_id": "A1",
                "ecosystem": "heron",
                "package": "libz",
                "ranges": [{"introduced": None, "fixed": "1.1"}],
                "severity": 50,
                "likelihood": 100,
                "day": 1,
            },
        )
        assert st == 201
        assert adv_resp["advisory"]["amended_day"] is None
        assert adv_resp["advisory"]["withdrawn_day"] is None

        assert (
            c.request(
                "POST",
                "/deployments/d1/scans",
                token="scan tok #1",
                idem_key="s1",
                json_body={
                    "day": 2,
                    "packages": [{"ecosystem": "heron", "package": "libz", "version": "1.1"}],
                },
            )[0]
            == 200
        )

        # §4 check order on /amendments: 401 -> 403 -> 404 -> 422 -> idem -> 409 stale -> 409 withdrawn
        assert c.request("POST", "/advisories/A1/amendments", json_body={"day": 3, "severity": 80})[0] == 401
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="ops tok #1",
                idem_key="bad-role",
                json_body={"day": 3, "severity": 80},
            )[0]
            == 403
        )
        assert (
            c.request(
                "POST",
                "/advisories/MISSING/amendments",
                token="feed tok #1",
                idem_key="missing-adv",
                json_body={"day": 3, "severity": 80},
            )[0]
            == 404
        )
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="feed tok #1",
                json_body={"day": 3, "severity": 80},
            )[0]
            == 422
        )
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="feed tok #1",
                idem_key="empty-amend",
                json_body={"day": 3},
            )[0]
            == 422
        )
        # Ranges validated in advisory's ecosystem (heron rejects wren semver pre-release)
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="feed tok #1",
                idem_key="bad-eco-range",
                json_body={"day": 3, "ranges": [{"introduced": "1.0.0-rc.1", "fixed": None}]},
            )[0]
            == 422
        )
        # Stale time recorded idempotently
        st, err = c.request(
            "POST",
            "/advisories/A1/amendments",
            token="feed tok #1",
            idem_key="stale-amend",
            json_body={"day": 1, "severity": 90},
        )
        assert st == 409 and err["error"]["code"] == "stale_time"
        # Retry stale_time even after day advances
        st, amend_ok = c.request(
            "POST",
            "/advisories/A1/amendments",
            token="feed tok #1",
            idem_key="am-1",
            json_body={
                "day": 4,
                "ranges": [{"introduced": None, "fixed": "1.2"}],
                "severity": 92,
            },
        )
        assert st == 200
        assert amend_ok["advisory"]["amended_day"] == 4
        assert amend_ok["advisory"]["withdrawn_day"] is None
        assert amend_ok["advisory"]["severity"] == 92
        st_rep, err_rep = c.request(
            "POST",
            "/advisories/A1/amendments",
            token="feed tok #1",
            idem_key="stale-amend",
            json_body={"day": 1, "severity": 90},
        )
        assert st_rep == 409 and err_rep["error"]["code"] == "stale_time"
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="feed tok #1",
                idem_key="am-1",
                json_body={"day": 4, "severity": 10},
            )[0]
            == 409
        )

        # Exposure opened on day 4 with dynamic fix_by = 4 + 7 = 11
        exps = c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"]
        assert len(exps) == 1
        assert exps[0]["opened_day"] == 4 and exps[0]["fix_by"] == 11

        # Second amendment on day 6 changes severity back to 50 -> fix_by moves to 4 + 90 = 94
        st, am2 = c.request(
            "POST",
            "/advisories/A1/amendments",
            token="feed tok #1",
            idem_key="am-2",
            json_body={"day": 6, "severity": 50},
        )
        assert st == 200 and am2["advisory"]["amended_day"] == 6
        exps_now = c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"]
        assert exps_now[0]["fix_by"] == 94
        # Reading as_of=4 uses severity on day 4 (92 -> fix_by=11)
        exps_4 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=4")[1]["exposures"]
        assert exps_4[0]["fix_by"] == 11

        # Withdrawal validation & precedence
        assert (
            c.request(
                "POST",
                "/advisories/A1/withdrawal",
                token="feed tok #1",
                idem_key="wd-extra",
                json_body={"day": 8, "extra": 1},
            )[0]
            == 422
        )
        st, wd = c.request(
            "POST",
            "/advisories/A1/withdrawal",
            token="feed tok #1",
            idem_key="wd-1",
            json_body={"day": 8},
        )
        assert st == 200 and wd["advisory"]["withdrawn_day"] == 8 and wd["advisory"]["amended_day"] == 6
        assert c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"] == []
        assert len(c.request("GET", "/exposures", token="ops tok #1", query="as_of=7")[1]["exposures"]) == 1

        # Amending, withdrawing, or flagging withdrawn advisory -> 409 withdrawn (idempotently)
        for ep_suffix, body, ik in (
            ("amendments", {"day": 9, "severity": 10}, "after-wd-am"),
            ("withdrawal", {"day": 9}, "after-wd-wd"),
            ("exploited", {"day": 9}, "after-wd-ex"),
        ):
            st_w, err_w = c.request(
                "POST",
                f"/advisories/A1/{ep_suffix}",
                token="feed tok #1",
                idem_key=ik,
                json_body=body,
            )
            assert st_w == 409 and err_w["error"]["code"] == "withdrawn"
            st_w2, _ = c.request(
                "POST",
                f"/advisories/A1/{ep_suffix}",
                token="feed tok #1",
                idem_key=ik,
                json_body=body,
            )
            assert st_w2 == 409

        got_adv = c.request("GET", "/advisories/A1", token="ops tok #1")[1]["advisory"]
        assert got_adv["amended_day"] == 6 and got_adv["withdrawn_day"] == 8
    finally:
        svc.close()


def test_exploited_since_validation_precedence_and_known(tmp_path: Path) -> None:
    svc, c = _setup_basic_s4(tmp_path, "since.db")
    try:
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
                "/deployments/d1/scans",
                token="scan tok #1",
                idem_key="s1",
                json_body={"day": 0, "packages": [{"package": "libz", "version": "1.0.0"}]},
            )[0]
            == 200
        )
        assert (
            c.request(
                "POST",
                "/advisories",
                token="feed tok #1",
                idem_key="a1",
                json_body={
                    "advisory_id": "A1",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "2.0.0"}],
                    "severity": 50,
                    "likelihood": 100,
                    "day": 5,
                },
            )[0]
            == 201
        )

        # Invalid `since` types/bounds -> 422
        for idx, bad_since in enumerate((None, True, False, "6", 4.5, -1, 11)):
            st = c.request(
                "POST",
                "/advisories/A1/exploited",
                token="feed tok #1",
                idem_key=f"bad-since-{idx}",
                json_body={"day": 10, "since": bad_since},
            )[0]
            assert st == 422

        # before_publication -> 409 (since=4 < published_day=5)
        st, err = c.request(
            "POST",
            "/advisories/A1/exploited",
            token="feed tok #1",
            idem_key="before-pub",
            json_body={"day": 10, "since": 4},
        )
        assert st == 409 and err["error"]["code"] == "before_publication"

        # Valid late flag on day 12 with since=7
        st, res = c.request(
            "POST",
            "/advisories/A1/exploited",
            token="feed tok #1",
            idem_key="ok-since",
            json_body={"day": 12, "since": 7},
        )
        assert st == 200
        assert res["advisory"]["exploited_day"] == 7
        assert res["advisory"]["amended_day"] is None and res["advisory"]["withdrawn_day"] is None

        # Already exploited -> 409 already_exploited (even if since < published_day)
        st2, err2 = c.request(
            "POST",
            "/advisories/A1/exploited",
            token="feed tok #1",
            idem_key="dup-exp",
            json_body={"day": 12, "since": 1},
        )
        assert st2 == 409 and err2["error"]["code"] == "already_exploited"

        # Bitemporal `known`: at end of day 10, A1 was NOT yet known exploited; at day 12 it IS
        sum_10_known_10 = c.request("GET", "/summary", token="ops tok #1", query="as_of=10&known=10")[1]
        assert sum_10_known_10["exploited_open"] == 0
        assert sum_10_known_10["risk"] == 3 * 50

        sum_10_live = c.request("GET", "/summary", token="ops tok #1", query="as_of=10")[1]
        assert sum_10_live["exploited_open"] == 1
        assert sum_10_live["risk"] == 3 * 50 * 10

        sum_10_known_12 = c.request("GET", "/summary", token="ops tok #1", query="as_of=10&known=12")[1]
        assert sum_10_known_12 == sum_10_live
    finally:
        svc.close()


def test_late_scans_moment_ordering_and_known(tmp_path: Path) -> None:
    svc, c = _setup_basic_s4(tmp_path, "late_scans.db")
    try:
        for ver in ("1.0.0", "1.1.0", "1.2.0"):
            assert (
                c.request(
                    "POST",
                    "/releases",
                    token="feed tok #1",
                    idem_key=f"rel-{ver}",
                    json_body={"package": "libz", "version": ver, "day": 0},
                )[0]
                == 201
            )
        assert (
            c.request(
                "POST",
                "/advisories",
                token="feed tok #1",
                idem_key="adv-1",
                json_body={
                    "advisory_id": "A1",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "1.2.0"}],
                    "severity": 80,
                    "likelihood": 100,
                    "day": 0,
                },
            )[0]
            == 201
        )

        # d1 scanned on day 10 running clean 1.2.0
        assert (
            c.request(
                "POST",
                "/deployments/d1/scans",
                token="scan tok #1",
                idem_key="s-d1-10",
                json_body={"day": 10, "packages": [{"package": "libz", "version": "1.2.0"}]},
            )[0]
            == 200
        )
        # Advance highest day to 18
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="rel-18",
                json_body={"package": "libq", "version": "1.0.0", "day": 18},
            )[0]
            == 201
        )

        # Scan with day = 18 - 15 = 3 -> 409 stale_time
        st, err = c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="s-too-late",
            json_body={"day": 3, "packages": [{"package": "libz", "version": "1.0.0"}]},
        )
        assert st == 409 and err["error"]["code"] == "stale_time"

        # Late scan on day = 18 - 14 = 4 arrives on day 18: must NOT clobber d1's day-10 packages or last_scan_day!
        st, scan_resp = c.request(
            "POST",
            "/deployments/d1/scans",
            token="scan tok #1",
            idem_key="s-d1-4",
            json_body={"day": 4, "packages": [{"package": "libz", "version": "1.0.0"}]},
        )
        assert st == 200
        assert scan_resp["deployment"]["last_scan_day"] == 10
        assert scan_resp["deployment"]["packages"] == [
            {"ecosystem": "plain", "package": "libz", "version": "1.2.0"}
        ]
        # No live exposure now (day 10 scan fixed it!)
        assert c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"] == []

        # `as_of=5`: now known that d1 was exposed on days 4..9!
        exps_5 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=5")[1]["exposures"]
        assert len(exps_5) == 1 and exps_5[0]["opened_day"] == 4 and exps_5[0]["version"] == "1.0.0"

        # `as_of=5&known=10`: on day 10, the day-4 late scan hadn't arrived yet!
        exps_5_k10 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=5&known=10")[1]["exposures"]
        assert exps_5_k10 == []

        # `as_of=5&known=18`: on day 18, it HAS arrived!
        exps_5_k18 = c.request("GET", "/exposures", token="ops tok #1", query="as_of=5&known=18")[1]["exposures"]
        assert exps_5_k18 == exps_5

        # `GET /deployments/d1?as_of=5` sees day-4 scan; `as_of=10` sees day-10 scan; `known` rejected
        d1_5 = c.request("GET", "/deployments/d1", token="ops tok #1", query="as_of=5")[1]["deployment"]
        assert d1_5["last_scan_day"] == 4 and d1_5["packages"][0]["version"] == "1.0.0"
        d1_10 = c.request("GET", "/deployments/d1", token="ops tok #1", query="as_of=10")[1]["deployment"]
        assert d1_10["last_scan_day"] == 10 and d1_10["packages"][0]["version"] == "1.2.0"
        assert c.request("GET", "/deployments/d1", token="ops tok #1", query="as_of=5&known=10")[0] == 422

        # Validation errors for `known`: without as_of, < as_of, > highest_day
        assert c.request("GET", "/exposures", token="ops tok #1", query="known=10")[0] == 422
        assert c.request("GET", "/summary", token="ops tok #1", query="known=10")[0] == 422
        assert c.request("GET", "/exposures", token="ops tok #1", query="as_of=10&known=9")[0] == 422
        assert c.request("GET", "/summary", token="ops tok #1", query="as_of=10&known=9")[0] == 422
        assert c.request("GET", "/exposures", token="ops tok #1", query="as_of=5&known=19")[0] == 422
    finally:
        svc.close()


def test_acceptances_contract_rule4_overdue_and_overlapping(tmp_path: Path) -> None:
    svc, c = _setup_basic_s4(tmp_path, "accept.db")
    try:
        for ver in ("1.0.0", "1.2.0"):
            assert (
                c.request(
                    "POST",
                    "/releases",
                    token="feed tok #1",
                    idem_key=f"rel-{ver}",
                    json_body={"package": "libz", "version": ver, "day": 0},
                )[0]
                == 201
            )
        assert (
            c.request(
                "POST",
                "/advisories",
                token="feed tok #1",
                idem_key="a1",
                json_body={
                    "advisory_id": "A1",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "1.2.0"}],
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
                idem_key="s1",
                json_body={"day": 0, "packages": [{"package": "libz", "version": "1.0.0"}]},
            )[0]
            == 200
        )

        # §4 check order for /acceptances
        assert c.request("POST", "/acceptances", json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 10, "day": 1})[0] == 401
        assert (
            c.request(
                "POST",
                "/acceptances",
                token="feed tok #1",
                idem_key="bad-role",
                json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 10, "day": 1},
            )[0]
            == 403
        )
        # until < day -> 422
        assert (
            c.request(
                "POST",
                "/acceptances",
                token="team-1 tok!",
                idem_key="bad-until",
                json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 4, "day": 5},
            )[0]
            == 422
        )
        # Another team's deployment -> 404 (idempotent)
        st404, err404 = c.request(
            "POST",
            "/acceptances",
            token="team-1 tok!",
            idem_key="other-team",
            json_body={"deployment_id": "d2", "advisory_id": "A1", "until": 10, "day": 1},
        )
        assert st404 == 404 and err404["error"]["code"] == "not_found"
        # Unknown/unexposed advisory -> 409 not_exposed
        st409, err409 = c.request(
            "POST",
            "/acceptances",
            token="team-1 tok!",
            idem_key="not-exp",
            json_body={"deployment_id": "d1", "advisory_id": "NOPE", "until": 10, "day": 1},
        )
        assert st409 == 409 and err409["error"]["code"] == "not_exposed"

        # Overlapping acceptances: [2, 20] and [10, 15] -> max(until) == 20
        st, acc1 = c.request(
            "POST",
            "/acceptances",
            token="team-1 tok!",
            idem_key="acc-1",
            json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 20, "day": 2},
        )
        assert st == 201 and acc1["acceptance"] == {
            "deployment_id": "d1",
            "advisory_id": "A1",
            "from": 2,
            "until": 20,
        }
        assert (
            c.request(
                "POST",
                "/acceptances",
                token="ops tok #1",
                idem_key="acc-2",
                json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 15, "day": 10},
            )[0]
            == 201
        )
        # Flag exploited on day 10
        assert (
            c.request(
                "POST",
                "/advisories/A1/exploited",
                token="feed tok #1",
                idem_key="exp-10",
                json_body={"day": 10},
            )[0]
            == 200
        )

        # On day 10 (fix_by=7, so otherwise overdue): accepted_until == 20, overdue == False, risk == 0, exploited == True
        row10 = c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"][0]
        assert row10["accepted_until"] == 20
        assert row10["overdue"] is False
        assert row10["exploited"] is True
        sum10 = c.request("GET", "/summary", token="ops tok #1")[1]
        assert sum10 == {"day": 10, "open_exposures": 1, "overdue": 0, "exploited_open": 1, "risk": 0}

        # Rule 4: plan on day 12 (d1 window includes 12%7 == 5) with slots=5 leaves d1 un-upgraded (0 upgrades!)
        st, plan12 = c.request(
            "POST",
            "/plans",
            token="ops tok #1",
            idem_key="plan-12",
            json_body={"day": 12, "slots": 5},
        )
        assert st == 201 and plan12["plan"]["upgrades"] == []

        # On day 21 (> until=20): acceptance expired -> overdue == True, risk resumes!
        assert (
            c.request(
                "POST",
                "/releases",
                token="feed tok #1",
                idem_key="rel-21",
                json_body={"package": "libq", "version": "1.0.0", "day": 21},
            )[0]
            == 201
        )
        row21 = c.request("GET", "/exposures", token="ops tok #1")[1]["exposures"][0]
        assert row21["accepted_until"] is None and row21["overdue"] is True
        sum21 = c.request("GET", "/summary", token="ops tok #1")[1]
        assert sum21["overdue"] == 1 and sum21["risk"] == 3 * 95 * 10 * 5
    finally:
        svc.close()


def test_stage3_import_preserves_min_as_of_sets_min_scan_known_and_late_scan(tmp_path: Path) -> None:
    svc, c = _setup_basic_s4(tmp_path, "s3imp.db")
    try:
        req_s3_adv = {
            "advisory_id": "A1",
            "ecosystem": "plain",
            "package": "libz",
            "ranges": [{"introduced": None, "fixed": "1.2.0"}],
            "severity": 50,
            "likelihood": 100,
            "day": 3,
        }
        canon_s3_adv = json.dumps(req_s3_adv, sort_keys=True, separators=(",", ":"))
        resp_s3_adv = json.dumps(
            {
                "advisory": {
                    "advisory_id": "A1",
                    "ecosystem": "plain",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "1.2.0"}],
                    "severity": 50,
                    "likelihood": 100,
                    "published_day": 3,
                    "exploited_day": None,
                }
            },
            separators=(",", ":"),
        )
        state_v3 = {
            "highest_accepted_day": 10,
            "min_as_of_day": 2,
            "teams": [{"team_id": "t1", "token": "t1-tok"}],
            "role_tokens": {"feed": "f-tok", "scanner": "s-tok", "ops": "o-tok"},
            "used_tokens": ["f-tok", "o-tok", "s-tok", "t1-tok"],
            "deployments": [
                {
                    "deployment_id": "d1",
                    "team_id": "t1",
                    "criticality": 3,
                    "windows": [0, 3],
                    "packages": [{"ecosystem": "plain", "package": "libz", "version": "1.0.0"}],
                    "last_scan_day": 5,
                }
            ],
            "releases": [
                {"ecosystem": "plain", "package": "libz", "version": "1.0.0", "day": 0, "requires": []},
                {"ecosystem": "plain", "package": "libz", "version": "1.2.0", "day": 0, "requires": []},
            ],
            "yanks": [],
            "freezes": [],
            "advisories": [
                {
                    "advisory_id": "A1",
                    "ecosystem": "plain",
                    "package": "libz",
                    "ranges": [{"introduced": None, "fixed": "1.2.0"}],
                    "severity": 50,
                    "likelihood": 100,
                    "published_day": 3,
                    "exploited_day": None,
                }
            ],
            "exposures": [
                {
                    "deployment_id": "d1",
                    "advisory_id": "A1",
                    "ecosystem": "plain",
                    "package": "libz",
                    "version": "1.0.0",
                    "opened_day": 5,
                    "fix_by": 95,
                }
            ],
            "plans": [],
            "idempotency": [
                {
                    "caller_id": "feed",
                    "key": "s3-adv-key",
                    "path": "/advisories",
                    "canonical_body": canon_s3_adv,
                    "status": 201,
                    "response_body": resp_s3_adv,
                }
            ],
            "deployment_settings_history": [
                {"deployment_id": "d1", "day": 2, "criticality": 3, "windows": [0, 3]}
            ],
            "deployment_scan_history": [
                {
                    "deployment_id": "d1",
                    "day": 5,
                    "packages": [{"ecosystem": "plain", "package": "libz", "version": "1.0.0"}],
                }
            ],
            "exposure_history": [
                {
                    "deployment_id": "d1",
                    "advisory_id": "A1",
                    "ecosystem": "plain",
                    "package": "libz",
                    "version": "1.0.0",
                    "opened_day": 5,
                    "fix_by": 95,
                    "valid_from_day": 5,
                    "valid_until_day": None,
                }
            ],
        }
        doc_v3 = {
            "format": "exposure-stage3-export",
            "version": 3,
            "state": state_v3,
            "checksum": compute_export_checksum(state_v3, "exposure-stage3-v3:"),
        }
        assert c.request("POST", "/_test/import", json_body=doc_v3)[0] == 204

        # 1. Pre-export idempotency replays verbatim (NO amended_day/withdrawn_day injected)
        st_rep, adv_rep = c.request(
            "POST",
            "/advisories",
            token="f-tok",
            idem_key="s3-adv-key",
            json_body=req_s3_adv,
        )
        assert st_rep == 201
        assert "amended_day" not in adv_rep["advisory"]
        assert "withdrawn_day" not in adv_rep["advisory"]

        # 2. Post-import GETs include Stage 4 fields
        adv_get = c.request("GET", "/advisories/A1", token="o-tok")[1]["advisory"]
        assert adv_get["amended_day"] is None and adv_get["withdrawn_day"] is None

        # 3. min_as_of_day == 2 preserved (2 -> 200, 1 -> 422)
        assert c.request("GET", "/summary", token="o-tok", query="as_of=2")[0] == 200
        assert c.request("GET", "/summary", token="o-tok", query="as_of=1")[0] == 422
        assert c.request("GET", "/exposures", token="o-tok", query="as_of=6")[1]["exposures"][0]["accepted_until"] is None

        # 4. min_known_day == 10, min_scan_day == 10
        assert c.request("GET", "/summary", token="o-tok", query="as_of=5&known=9")[0] == 422
        assert c.request("GET", "/exposures", token="o-tok", query="as_of=5&known=9")[0] == 422
        assert c.request("GET", "/summary", token="o-tok", query="as_of=5&known=10")[0] == 200
        assert c.request("POST", "/deployments/d1/scans", token="s-tok", idem_key="too-early", json_body={"day": 9, "packages": []})[0] == 409

        # 5. Advance to day 15 via amendment (changes severity -> shifts pre-import exposure fix_by!)
        assert (
            c.request(
                "POST",
                "/advisories/A1/amendments",
                token="f-tok",
                idem_key="am-15",
                json_body={"day": 15, "severity": 95},
            )[0]
            == 200
        )
        assert c.request("GET", "/exposures", token="o-tok")[1]["exposures"][0]["fix_by"] == 12
        assert c.request("GET", "/exposures", token="o-tok", query="as_of=10")[1]["exposures"][0]["fix_by"] == 95

        # 6. Late scan dated day == H_import (10) closing d1's exposure: updates as_of=10 without altering as_of=10&known=10!
        assert (
            c.request(
                "POST",
                "/deployments/d1/scans",
                token="s-tok",
                idem_key="scan-10",
                json_body={"day": 10, "packages": [{"ecosystem": "plain", "package": "libz", "version": "1.2.0"}]},
            )[0]
            == 200
        )
        assert c.request("GET", "/exposures", token="o-tok", query="as_of=10")[1]["exposures"] == []
        assert c.request("GET", "/summary", token="o-tok", query="as_of=10")[1]["open_exposures"] == 0
        k10 = c.request("GET", "/exposures", token="o-tok", query="as_of=10&known=10")[1]["exposures"]
        assert len(k10) == 1 and k10[0]["opened_day"] == 5
        assert c.request("GET", "/summary", token="o-tok", query="as_of=10&known=10")[1]["open_exposures"] == 1
        assert c.request("GET", "/exposures", token="o-tok", query="as_of=6")[1]["exposures"][0]["opened_day"] == 5
    finally:
        svc.close()


def test_sqlite_reload_stage4_bitemporal_and_acceptances(tmp_path: Path) -> None:
    db_path = str(tmp_path / "reload_s4.db")
    svc1 = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    c1 = Client(svc1)
    assert c1.request("POST", "/_test/reset", json_body=_default_reset_payload())[0] == 204
    assert c1.request("POST", "/releases", token="feed tok #1", idem_key="r1", json_body={"package": "libz", "version": "1.0.0", "day": 0})[0] == 201
    assert c1.request("POST", "/releases", token="feed tok #1", idem_key="r2", json_body={"package": "libz", "version": "1.2.0", "day": 0})[0] == 201
    assert c1.request("POST", "/advisories", token="feed tok #1", idem_key="a1", json_body={"advisory_id": "A1", "package": "libz", "ranges": [{"introduced": None, "fixed": "1.2.0"}], "severity": 50, "likelihood": 100, "day": 0})[0] == 201
    assert c1.request("POST", "/deployments/d1/scans", token="scan tok #1", idem_key="s1", json_body={"day": 1, "packages": [{"package": "libz", "version": "1.0.0"}]})[0] == 200
    assert c1.request("POST", "/acceptances", token="team-1 tok!", idem_key="ac1", json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 20, "day": 3})[0] == 201
    assert c1.request("POST", "/advisories/A1/amendments", token="feed tok #1", idem_key="am1", json_body={"day": 6, "severity": 95})[0] == 200
    assert c1.request("POST", "/advisories/A1/exploited", token="feed tok #1", idem_key="ex1", json_body={"day": 10, "since": 4})[0] == 200
    assert c1.request("POST", "/deployments/d2/scans", token="scan tok #1", idem_key="s2", json_body={"day": 2, "packages": [{"package": "libz", "version": "1.0.0"}]})[0] == 200

    snap_live = c1.request("GET", "/summary", token="ops tok #1")[1]
    snap_k5 = c1.request("GET", "/summary", token="ops tok #1", query="as_of=5&known=5")[1]
    snap_exps = c1.request("GET", "/exposures", token="ops tok #1", query="as_of=6")[1]
    svc1.close()

    svc2 = ExposureService(db_path=db_path, plan_fn=_stub_build_plan)
    try:
        c2 = Client(svc2)
        assert c2.request("GET", "/summary", token="ops tok #1")[1] == snap_live
        assert c2.request("GET", "/summary", token="ops tok #1", query="as_of=5&known=5")[1] == snap_k5
        assert c2.request("GET", "/exposures", token="ops tok #1", query="as_of=6")[1] == snap_exps
        # Idempotency survives restart
        assert c2.request("POST", "/acceptances", token="team-1 tok!", idem_key="ac1", json_body={"deployment_id": "d1", "advisory_id": "A1", "until": 20, "day": 3})[0] == 201
    finally:
        svc2.close()


def test_max_scale_bitemporal_latency(tmp_path: Path) -> None:
    import time

    svc = ExposureService(db_path=str(tmp_path / "scale.db"), plan_fn=_stub_build_plan)
    try:
        c = Client(svc)
        teams = [{"team_id": f"t{i}", "token": f"tok-t{i}"} for i in range(20)]
        deps = [
            {
                "deployment_id": f"d{i:03d}",
                "team_id": f"t{i % 20}",
                "criticality": (i % 5) + 1,
                "windows": [i % 7, (i + 3) % 7],
            }
            for i in range(300)
        ]
        assert (
            c.request(
                "POST",
                "/_test/reset",
                json_body={
                    "teams": teams,
                    "deployments": deps,
                    "feed_token": "f-tok",
                    "scanner_token": "s-tok",
                    "ops_token": "o-tok",
                },
            )[0]
            == 204
        )
        for p in range(100):
            for v in ("1.0.0", "1.1.0"):
                assert (
                    c.request(
                        "POST",
                        "/releases",
                        token="f-tok",
                        idem_key=f"r-{p}-{v}",
                        json_body={"package": f"pkg-{p:03d}", "version": v, "day": 0},
                    )[0]
                    == 201
                )
        for a in range(600):
            assert (
                c.request(
                    "POST",
                    "/advisories",
                    token="f-tok",
                    idem_key=f"a-{a}",
                    json_body={
                        "advisory_id": f"ADV-{a:04d}",
                        "package": f"pkg-{a % 100:03d}",
                        "ranges": [{"introduced": None, "fixed": "1.1.0"}],
                        "severity": 60 + (a % 35),
                        "likelihood": 100,
                        "day": 0,
                    },
                )[0]
                == 201
            )
        for i in range(300):
            pkgs = [{"package": f"pkg-{(i * 7 + j) % 100:03d}", "version": "1.0.0"} for j in range(30)]
            assert (
                c.request(
                    "POST",
                    f"/deployments/d{i:03d}/scans",
                    token="s-tok",
                    idem_key=f"s0-{i}",
                    json_body={"day": 1, "packages": pkgs},
                )[0]
                == 200
            )
        # Advance to day 20 and inject 20 late scans dated day 8
        assert (
            c.request(
                "POST",
                "/advisories/ADV-0000/amendments",
                token="f-tok",
                idem_key="am-20",
                json_body={"day": 20, "severity": 95},
            )[0]
            == 200
        )
        for i in range(20):
            pkgs = [{"package": f"pkg-{(i * 7 + j) % 100:03d}", "version": "1.1.0"} for j in range(30)]
            assert (
                c.request(
                    "POST",
                    f"/deployments/d{i:03d}/scans",
                    token="s-tok",
                    idem_key=f"slate-{i}",
                    json_body={"day": 8, "packages": pkgs},
                )[0]
                == 200
            )

        # Measure uncached & cached /summary and /exposures bitemporal p99 latency
        sum_lats: list[float] = []
        exp_lats: list[float] = []
        for idx in range(30):
            as_of = 5 + (idx % 12)
            known = 10 + (idx % 10)
            if known < as_of:
                known = as_of
            svc._summary_cache.clear()
            svc._known_dep_cache.clear()
            t0 = time.perf_counter()
            st, _ = c.request("GET", "/summary", token="o-tok", query=f"as_of={as_of}&known={known}")
            assert st == 200
            sum_lats.append((time.perf_counter() - t0) * 1000)

            t1 = time.perf_counter()
            st2, _ = c.request("GET", "/exposures", token="o-tok", query=f"as_of={as_of}&known={known}&limit=100")
            assert st2 == 200
            exp_lats.append((time.perf_counter() - t1) * 1000)

        sum_lats.sort()
        exp_lats.sort()
        assert sum_lats[28] < 250.0, f"Cold uncached summary p95 {sum_lats[28]:.2f} ms"
        assert sum_lats[29] < 500.0, f"Cold uncached summary max {sum_lats[29]:.2f} ms"
        assert exp_lats[29] < 50.0, f"Exposures max {exp_lats[29]:.2f} ms"
        # Warm / cached summary p99 << 20 ms
        assert c.request("GET", "/summary", token="o-tok", query="as_of=8&known=10")[0] == 200
        warm_lats: list[float] = []
        for idx in range(50):
            t0 = time.perf_counter()
            st, _ = c.request("GET", "/summary", token="o-tok", query="as_of=8&known=10")
            assert st == 200
            warm_lats.append((time.perf_counter() - t0) * 1000)
        warm_lats.sort()
        assert warm_lats[49] < 20.0, f"Warm summary max {warm_lats[49]:.2f} ms"
    finally:
        svc.close()
