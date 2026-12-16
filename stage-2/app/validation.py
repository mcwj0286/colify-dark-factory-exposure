"""Strict JSON parsing and request/export schema validation for Exposure Stage 2."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from app.domain import (
    ECOSYSTEM_SET,
    ID_RE,
    PACKAGE_RE,
    ApiError,
    parse_version,
    upgrade_slot_cost,
)


EXPORT_FORMAT_V1 = "exposure-stage1-export"
EXPORT_VERSION_V1 = 1
_CHECKSUM_PREFIX_V1 = "exposure-stage1-v1:"

EXPORT_FORMAT = "exposure-stage2-export"
EXPORT_VERSION = 2
_CHECKSUM_PREFIX = "exposure-stage2-v2:"

_LIMIT_RE = re.compile(r"^[0-9]+\Z")


def _validation_error(message: str) -> ApiError:
    return ApiError(422, "validation_failed", message)


def canonical_json(obj: Any) -> str:
    """Serialize validated JSON value deterministically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_export_checksum(
    state_obj: dict[str, Any], prefix: str = _CHECKSUM_PREFIX
) -> str:
    """Compute canonical SHA-256 checksum over exported state."""
    payload = (prefix + canonical_json(state_obj)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_strict_json_object(raw_body: bytes) -> dict[str, Any]:
    """Decode UTF-8 JSON object rejecting NaN/Infinity, duplicate keys, and non-objects."""
    if not raw_body:
        raise _validation_error("Request body must be a JSON object")
    try:
        text = raw_body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _validation_error("Request body must be valid UTF-8") from exc

    def _reject_constant(value: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {value!r} is not allowed")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except ValueError as exc:
        raise _validation_error(f"Invalid JSON body: {exc}") from exc

    if not isinstance(parsed, dict):
        raise _validation_error("Request body must be a JSON object")
    return parsed


def _require_exact_keys(obj: dict[str, Any], expected: set[str], label: str) -> None:
    keys = set(obj.keys())
    if keys != expected:
        extra = sorted(keys - expected)
        missing = sorted(expected - keys)
        parts: list[str] = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        raise _validation_error(f"Invalid fields in {label}: {', '.join(parts)}")


def _require_allowed_keys(obj: dict[str, Any], allowed: set[str], label: str) -> None:
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        raise _validation_error(f"Unexpected fields in {label}: {extra}")


def _require_int(
    val: Any, name: str, minimum: int | None = None, maximum: int | None = None
) -> int:
    if type(val) is not int:
        raise _validation_error(f"{name} must be an integer")
    if minimum is not None and val < minimum:
        raise _validation_error(f"{name} must be >= {minimum}")
    if maximum is not None and val > maximum:
        raise _validation_error(f"{name} must be <= {maximum}")
    return val


def _require_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or len(val) == 0:
        raise _validation_error(f"{name} must be a non-empty string")
    return val


def _require_id(val: Any, name: str) -> str:
    if not isinstance(val, str) or ID_RE.match(val) is None:
        raise _validation_error(f"{name} must match id pattern")
    return val


def _require_package(val: Any, name: str) -> str:
    if not isinstance(val, str) or PACKAGE_RE.match(val) is None:
        raise _validation_error(f"{name} must match package pattern")
    return val


def _require_ecosystem(val: Any, name: str) -> str:
    if not isinstance(val, str) or val not in ECOSYSTEM_SET:
        raise _validation_error(f"{name} must be one of plain, wren, heron, crane")
    return val


def _require_optional_ecosystem(obj: dict[str, Any], label: str) -> str:
    if "ecosystem" not in obj:
        return "plain"
    return _require_ecosystem(obj["ecosystem"], f"{label}.ecosystem")


def _require_version(ecosystem: str, val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise _validation_error(f"{name} must be a string")
    try:
        parse_version(ecosystem, val)
    except ValueError as exc:
        raise _validation_error(f"{name} must be a valid {ecosystem} version") from exc
    return val


def _require_windows(val: Any, name: str) -> list[int]:
    if not isinstance(val, list) or len(val) == 0:
        raise _validation_error(f"{name} must be a non-empty list")
    out: list[int] = []
    seen: set[int] = set()
    for idx, item in enumerate(val):
        day = _require_int(item, f"{name}[{idx}]", 0, 6)
        if day in seen:
            raise _validation_error(f"{name} must contain distinct integers")
        seen.add(day)
        out.append(day)
    return out


def validate_idempotency_key(values: list[str]) -> str:
    """Validate required Idempotency-Key header (1..200 chars, single header)."""
    if len(values) == 0:
        raise _validation_error("Missing required Idempotency-Key header")
    if len(values) > 1:
        raise _validation_error("Duplicate Idempotency-Key header")
    key = values[0]
    if not (1 <= len(key) <= 200):
        raise _validation_error("Idempotency-Key must be 1 to 200 characters")
    return key


def validate_reset_body(raw_body: bytes) -> dict[str, Any]:
    body = parse_strict_json_object(raw_body)
    _require_exact_keys(
        body,
        {"teams", "deployments", "feed_token", "scanner_token", "ops_token"},
        "reset body",
    )
    feed_token = _require_nonempty_str(body["feed_token"], "feed_token")
    scanner_token = _require_nonempty_str(body["scanner_token"], "scanner_token")
    ops_token = _require_nonempty_str(body["ops_token"], "ops_token")

    raw_teams = body["teams"]
    if not isinstance(raw_teams, list):
        raise _validation_error("teams must be a list")

    teams: list[dict[str, str]] = []
    team_ids: set[str] = set()
    all_tokens: list[str] = [feed_token, scanner_token, ops_token]
    for idx, item in enumerate(raw_teams):
        if not isinstance(item, dict):
            raise _validation_error(f"teams[{idx}] must be an object")
        _require_exact_keys(item, {"team_id", "token"}, f"teams[{idx}]")
        tid = _require_id(item["team_id"], f"teams[{idx}].team_id")
        tok = _require_nonempty_str(item["token"], f"teams[{idx}].token")
        if tid in team_ids:
            raise _validation_error(f"Duplicate team_id: {tid}")
        team_ids.add(tid)
        all_tokens.append(tok)
        teams.append({"team_id": tid, "token": tok})

    if len(all_tokens) != len(set(all_tokens)):
        raise _validation_error("All tokens in reset must be unique")

    raw_deployments = body["deployments"]
    if not isinstance(raw_deployments, list):
        raise _validation_error("deployments must be a list")

    deployments: list[dict[str, Any]] = []
    dep_ids: set[str] = set()
    for idx, item in enumerate(raw_deployments):
        if not isinstance(item, dict):
            raise _validation_error(f"deployments[{idx}] must be an object")
        _require_exact_keys(
            item,
            {"deployment_id", "team_id", "criticality", "windows"},
            f"deployments[{idx}]",
        )
        dep_id = _require_id(item["deployment_id"], f"deployments[{idx}].deployment_id")
        tid = _require_id(item["team_id"], f"deployments[{idx}].team_id")
        if dep_id in dep_ids:
            raise _validation_error(f"Duplicate deployment_id: {dep_id}")
        if tid not in team_ids:
            raise _validation_error(f"Unknown team_id {tid!r} in deployments[{idx}]")
        dep_ids.add(dep_id)
        criticality = _require_int(item["criticality"], f"deployments[{idx}].criticality", 1, 5)
        windows = _require_windows(item["windows"], f"deployments[{idx}].windows")
        deployments.append(
            {
                "deployment_id": dep_id,
                "team_id": tid,
                "criticality": criticality,
                "windows": windows,
            }
        )

    return {
        "teams": teams,
        "deployments": deployments,
        "feed_token": feed_token,
        "scanner_token": scanner_token,
        "ops_token": ops_token,
    }


def validate_tokens_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_allowed_keys(body, {"role", "team_id", "token", "day"}, "tokens body")
    if "token" not in body or "day" not in body:
        raise _validation_error("tokens body requires token and day")
    has_role = "role" in body
    has_team = "team_id" in body
    if has_role == has_team:
        raise _validation_error("tokens body must specify exactly one of role or team_id")

    day = _require_int(body["day"], "day", 0)
    token = _require_nonempty_str(body["token"], "token")
    out: dict[str, Any] = {"token": token, "day": day}
    if has_role:
        role = body["role"]
        if role not in ("feed", "scanner"):
            raise _validation_error("role must be 'feed' or 'scanner'")
        out["role"] = role
    else:
        out["team_id"] = _require_id(body["team_id"], "team_id")
    return out, canonical_json(body)


def validate_release_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_allowed_keys(body, {"ecosystem", "package", "version", "day"}, "release body")
    for req in ("package", "version", "day"):
        if req not in body:
            raise _validation_error(f"release body missing {req}")
    eco = _require_optional_ecosystem(body, "release body")
    pkg = _require_package(body["package"], "package")
    ver = _require_version(eco, body["version"], "version")
    day = _require_int(body["day"], "day", 0)
    return (
        {"ecosystem": eco, "package": pkg, "version": ver, "day": day},
        canonical_json(body),
    )


def validate_yank_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_allowed_keys(body, {"ecosystem", "package", "version", "day"}, "yank body")
    for req in ("package", "version", "day"):
        if req not in body:
            raise _validation_error(f"yank body missing {req}")
    eco = _require_optional_ecosystem(body, "yank body")
    pkg = _require_package(body["package"], "package")
    ver = _require_version(eco, body["version"], "version")
    day = _require_int(body["day"], "day", 0)
    return (
        {"ecosystem": eco, "package": pkg, "version": ver, "day": day},
        canonical_json(body),
    )


def _validate_ranges(
    ecosystem: str, raw_ranges: Any, name: str = "ranges"
) -> list[dict[str, str | None]]:
    if not isinstance(raw_ranges, list) or not (1 <= len(raw_ranges) <= 10):
        raise _validation_error(f"{name} must contain 1 to 10 ranges")
    out: list[dict[str, str | None]] = []
    for idx, item in enumerate(raw_ranges):
        if not isinstance(item, dict):
            raise _validation_error(f"{name}[{idx}] must be an object")
        _require_exact_keys(item, {"introduced", "fixed"}, f"{name}[{idx}]")
        intro = item["introduced"]
        fixed = item["fixed"]
        if intro is not None:
            intro = _require_version(ecosystem, intro, f"{name}[{idx}].introduced")
        if fixed is not None:
            fixed = _require_version(ecosystem, fixed, f"{name}[{idx}].fixed")
        if intro is not None and fixed is not None:
            if parse_version(ecosystem, intro) >= parse_version(ecosystem, fixed):
                raise _validation_error(f"{name}[{idx}].introduced must be older than fixed")
        out.append({"introduced": intro, "fixed": fixed})
    return out


def validate_advisory_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_allowed_keys(
        body,
        {"advisory_id", "ecosystem", "package", "ranges", "severity", "likelihood", "day"},
        "advisory body",
    )
    for req in ("advisory_id", "package", "ranges", "severity", "likelihood", "day"):
        if req not in body:
            raise _validation_error(f"advisory body missing {req}")
    eco = _require_optional_ecosystem(body, "advisory body")
    return (
        {
            "advisory_id": _require_id(body["advisory_id"], "advisory_id"),
            "ecosystem": eco,
            "package": _require_package(body["package"], "package"),
            "ranges": _validate_ranges(eco, body["ranges"]),
            "severity": _require_int(body["severity"], "severity", 0, 100),
            "likelihood": _require_int(body["likelihood"], "likelihood", 0, 1000),
            "day": _require_int(body["day"], "day", 0),
        },
        canonical_json(body),
    )


def validate_exploited_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_exact_keys(body, {"day"}, "exploited body")
    return {"day": _require_int(body["day"], "day", 0)}, canonical_json(body)


def validate_scan_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_exact_keys(body, {"day", "packages"}, "scan body")
    day = _require_int(body["day"], "day", 0)
    raw_packages = body["packages"]
    if not isinstance(raw_packages, list):
        raise _validation_error("packages must be a list")

    packages: list[dict[str, str]] = []
    seen_pkgs: set[tuple[str, str]] = set()
    for idx, item in enumerate(raw_packages):
        if not isinstance(item, dict):
            raise _validation_error(f"packages[{idx}] must be an object")
        _require_allowed_keys(item, {"ecosystem", "package", "version"}, f"packages[{idx}]")
        if "package" not in item or "version" not in item:
            raise _validation_error(f"packages[{idx}] requires package and version")
        eco = _require_optional_ecosystem(item, f"packages[{idx}]")
        pkg = _require_package(item["package"], f"packages[{idx}].package")
        ver = _require_version(eco, item["version"], f"packages[{idx}].version")
        if (eco, pkg) in seen_pkgs:
            raise _validation_error(f"Duplicate package in scan: {eco}/{pkg}")
        seen_pkgs.add((eco, pkg))
        packages.append({"ecosystem": eco, "package": pkg, "version": ver})
    return {"day": day, "packages": packages}, canonical_json(body)


def validate_change_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_allowed_keys(body, {"day", "criticality", "windows"}, "change body")
    if "day" not in body:
        raise _validation_error("change body requires day")
    if "criticality" not in body and "windows" not in body:
        raise _validation_error("change body requires criticality and/or windows")
    out: dict[str, Any] = {"day": _require_int(body["day"], "day", 0)}
    if "criticality" in body:
        out["criticality"] = _require_int(body["criticality"], "criticality", 1, 5)
    if "windows" in body:
        out["windows"] = _require_windows(body["windows"], "windows")
    return out, canonical_json(body)


def validate_freeze_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_exact_keys(body, {"deployment_id", "from", "until", "day"}, "freeze body")
    dep_id = _require_id(body["deployment_id"], "deployment_id")
    day = _require_int(body["day"], "day", 0)
    from_day = _require_int(body["from"], "from", day)
    until_day = _require_int(body["until"], "until", from_day)
    return (
        {
            "deployment_id": dep_id,
            "from": from_day,
            "until": until_day,
            "day": day,
        },
        canonical_json(body),
    )


def validate_plan_body(raw_body: bytes) -> tuple[dict[str, Any], str]:
    body = parse_strict_json_object(raw_body)
    _require_exact_keys(body, {"day", "slots"}, "plan body")
    return (
        {
            "day": _require_int(body["day"], "day", 0),
            "slots": _require_int(body["slots"], "slots", 0, 1000),
        },
        canonical_json(body),
    )


def validate_exposures_query(
    params: dict[str, list[str]],
) -> tuple[str | None, str | None, int, tuple[str, str] | None]:
    """Validate GET /exposures query params -> (deployment_id, ecosystem, limit, after_tuple)."""
    allowed = {"deployment_id", "ecosystem", "limit", "after"}
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise _validation_error(f"Unexpected query parameters: {extra}")

    for k, vals in params.items():
        if len(vals) != 1:
            raise _validation_error(f"Duplicate query parameter: {k}")

    dep_filter: str | None = None
    if "deployment_id" in params:
        dep_filter = params["deployment_id"][0]

    eco_filter: str | None = None
    if "ecosystem" in params:
        eco_filter = _require_ecosystem(params["ecosystem"][0], "ecosystem")

    limit = 100
    if "limit" in params:
        raw_limit = params["limit"][0]
        if _LIMIT_RE.match(raw_limit) is None:
            raise _validation_error("limit must be an integer from 1 to 500")
        limit = int(raw_limit)
        if not (1 <= limit <= 500):
            raise _validation_error("limit must be between 1 and 500")

    after_tuple: tuple[str, str] | None = None
    if "after" in params:
        raw_after = params["after"][0]
        parts = raw_after.split("/")
        if len(parts) != 2:
            raise _validation_error("after must be <deployment_id>/<advisory_id>")
        dep_part = _require_id(parts[0], "after.deployment_id")
        adv_part = _require_id(parts[1], "after.advisory_id")
        after_tuple = (dep_part, adv_part)

    return dep_filter, eco_filter, limit, after_tuple


def _validate_common_auth_and_tokens(state: dict[str, Any]) -> tuple[set[str], set[str]]:
    _require_int(state["highest_accepted_day"], "highest_accepted_day", 0)

    role_tokens = state["role_tokens"]
    if not isinstance(role_tokens, dict):
        raise _validation_error("role_tokens must be an object")
    _require_exact_keys(role_tokens, {"feed", "scanner", "ops"}, "role_tokens")
    active_tokens: list[str] = []
    for r in ("feed", "scanner", "ops"):
        tok = role_tokens[r]
        if tok is not None:
            _require_nonempty_str(tok, f"role_tokens.{r}")
            active_tokens.append(tok)

    raw_teams = state["teams"]
    if not isinstance(raw_teams, list):
        raise _validation_error("teams must be a list")
    team_ids: set[str] = set()
    for idx, t in enumerate(raw_teams):
        if not isinstance(t, dict):
            raise _validation_error(f"teams[{idx}] must be an object")
        _require_exact_keys(t, {"team_id", "token"}, f"teams[{idx}]")
        tid = _require_id(t["team_id"], f"teams[{idx}].team_id")
        tok = _require_nonempty_str(t["token"], f"teams[{idx}].token")
        if tid in team_ids:
            raise _validation_error(f"Duplicate team_id: {tid}")
        team_ids.add(tid)
        active_tokens.append(tok)

    if len(active_tokens) != len(set(active_tokens)):
        raise _validation_error("Duplicate active tokens in import")

    raw_used = state["used_tokens"]
    if not isinstance(raw_used, list):
        raise _validation_error("used_tokens must be a list")
    used_set: set[str] = set()
    for idx, tok in enumerate(raw_used):
        s = _require_nonempty_str(tok, f"used_tokens[{idx}]")
        if s in used_set:
            raise _validation_error("Duplicate used_tokens entry")
        used_set.add(s)
    if not set(active_tokens).issubset(used_set):
        raise _validation_error("All active tokens must be in used_tokens")

    return team_ids, used_set


def _validate_idempotency_list(raw_idem: Any) -> None:
    if not isinstance(raw_idem, list):
        raise _validation_error("idempotency must be a list")
    idem_keys: set[tuple[str, str]] = set()
    for idx, rec in enumerate(raw_idem):
        if not isinstance(rec, dict):
            raise _validation_error(f"idempotency[{idx}] must be an object")
        _require_exact_keys(
            rec,
            {"caller_id", "key", "path", "canonical_body", "status", "response_body"},
            f"idempotency[{idx}]",
        )
        cid = _require_nonempty_str(rec["caller_id"], f"idempotency[{idx}].caller_id")
        key = _require_nonempty_str(rec["key"], f"idempotency[{idx}].key")
        if len(key) > 200:
            raise _validation_error("Idempotency key too long in import")
        if (cid, key) in idem_keys:
            raise _validation_error("Duplicate idempotency key in import")
        idem_keys.add((cid, key))
        _require_nonempty_str(rec["path"], f"idempotency[{idx}].path")
        if not isinstance(rec["canonical_body"], str):
            raise _validation_error("canonical_body must be a string")
        _require_int(rec["status"], f"idempotency[{idx}].status", 100, 599)
        if not isinstance(rec["response_body"], str):
            raise _validation_error("response_body must be a string")


def _validate_and_migrate_v1(state: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(
        state,
        {
            "highest_accepted_day",
            "teams",
            "role_tokens",
            "used_tokens",
            "deployments",
            "releases",
            "advisories",
            "exposures",
            "plans",
            "idempotency",
        },
        "import state v1",
    )
    team_ids, _ = _validate_common_auth_and_tokens(state)

    raw_releases = state["releases"]
    if not isinstance(raw_releases, list):
        raise _validation_error("releases must be a list")
    release_set: set[tuple[str, str]] = set()
    migrated_releases: list[dict[str, Any]] = []
    for idx, rel in enumerate(raw_releases):
        if not isinstance(rel, dict):
            raise _validation_error(f"releases[{idx}] must be an object")
        _require_exact_keys(rel, {"package", "version", "day"}, f"releases[{idx}]")
        pkg = _require_package(rel["package"], f"releases[{idx}].package")
        ver = _require_version("plain", rel["version"], f"releases[{idx}].version")
        rday = _require_int(rel["day"], f"releases[{idx}].day", 0)
        if (pkg, ver) in release_set:
            raise _validation_error("Duplicate release in v1 import")
        release_set.add((pkg, ver))
        migrated_releases.append(
            {"ecosystem": "plain", "package": pkg, "version": ver, "day": rday}
        )

    raw_deps = state["deployments"]
    if not isinstance(raw_deps, list):
        raise _validation_error("deployments must be a list")
    dep_ids: set[str] = set()
    migrated_deps: list[dict[str, Any]] = []
    for idx, dep in enumerate(raw_deps):
        if not isinstance(dep, dict):
            raise _validation_error(f"deployments[{idx}] must be an object")
        _require_exact_keys(
            dep,
            {"deployment_id", "team_id", "criticality", "windows", "packages", "last_scan_day"},
            f"deployments[{idx}]",
        )
        did = _require_id(dep["deployment_id"], f"deployments[{idx}].deployment_id")
        tid = _require_id(dep["team_id"], f"deployments[{idx}].team_id")
        if did in dep_ids:
            raise _validation_error(f"Duplicate deployment_id: {did}")
        if tid not in team_ids:
            raise _validation_error(f"Unknown team_id {tid!r} in deployment")
        dep_ids.add(did)
        crit = _require_int(dep["criticality"], f"deployments[{idx}].criticality", 1, 5)
        wins = _require_windows(dep["windows"], f"deployments[{idx}].windows")
        lsd = dep["last_scan_day"]
        if lsd is not None:
            _require_int(lsd, f"deployments[{idx}].last_scan_day", 0)
        pkgs = dep["packages"]
        if not isinstance(pkgs, list):
            raise _validation_error(f"deployments[{idx}].packages must be a list")
        seen_p: set[str] = set()
        migrated_pkgs: list[dict[str, str]] = []
        for pidx, pitem in enumerate(pkgs):
            if not isinstance(pitem, dict):
                raise _validation_error(f"deployments[{idx}].packages[{pidx}] must be an object")
            _require_exact_keys(
                pitem, {"package", "version"}, f"deployments[{idx}].packages[{pidx}]"
            )
            pkg = _require_package(pitem["package"], f"deployments[{idx}].packages[{pidx}].package")
            ver = _require_version("plain", pitem["version"], f"deployments[{idx}].packages[{pidx}].version")
            if pkg in seen_p:
                raise _validation_error("Duplicate package in deployment")
            if (pkg, ver) not in release_set:
                raise _validation_error("Deployment runs unreleased package version")
            seen_p.add(pkg)
            migrated_pkgs.append({"ecosystem": "plain", "package": pkg, "version": ver})
        migrated_deps.append(
            {
                "deployment_id": did,
                "team_id": tid,
                "criticality": crit,
                "windows": wins,
                "packages": migrated_pkgs,
                "last_scan_day": lsd,
            }
        )

    raw_advs = state["advisories"]
    if not isinstance(raw_advs, list):
        raise _validation_error("advisories must be a list")
    adv_ids: set[str] = set()
    migrated_advs: list[dict[str, Any]] = []
    for idx, adv in enumerate(raw_advs):
        if not isinstance(adv, dict):
            raise _validation_error(f"advisories[{idx}] must be an object")
        _require_exact_keys(
            adv,
            {
                "advisory_id",
                "package",
                "ranges",
                "severity",
                "likelihood",
                "published_day",
                "exploited_day",
            },
            f"advisories[{idx}]",
        )
        aid = _require_id(adv["advisory_id"], f"advisories[{idx}].advisory_id")
        if aid in adv_ids:
            raise _validation_error(f"Duplicate advisory_id: {aid}")
        adv_ids.add(aid)
        pkg = _require_package(adv["package"], f"advisories[{idx}].package")
        rngs = _validate_ranges("plain", adv["ranges"], f"advisories[{idx}].ranges")
        sev = _require_int(adv["severity"], f"advisories[{idx}].severity", 0, 100)
        lik = _require_int(adv["likelihood"], f"advisories[{idx}].likelihood", 0, 1000)
        pday = _require_int(adv["published_day"], f"advisories[{idx}].published_day", 0)
        eday = adv["exploited_day"]
        if eday is not None:
            _require_int(eday, f"advisories[{idx}].exploited_day", 0)
        migrated_advs.append(
            {
                "advisory_id": aid,
                "ecosystem": "plain",
                "package": pkg,
                "ranges": rngs,
                "severity": sev,
                "likelihood": lik,
                "published_day": pday,
                "exploited_day": eday,
            }
        )

    raw_exps = state["exposures"]
    if not isinstance(raw_exps, list):
        raise _validation_error("exposures must be a list")
    exp_keys: set[tuple[str, str]] = set()
    migrated_exps: list[dict[str, Any]] = []
    for idx, exp in enumerate(raw_exps):
        if not isinstance(exp, dict):
            raise _validation_error(f"exposures[{idx}] must be an object")
        _require_exact_keys(
            exp,
            {"deployment_id", "advisory_id", "package", "version", "opened_day", "fix_by"},
            f"exposures[{idx}]",
        )
        did = _require_id(exp["deployment_id"], f"exposures[{idx}].deployment_id")
        aid = _require_id(exp["advisory_id"], f"exposures[{idx}].advisory_id")
        if did not in dep_ids or aid not in adv_ids:
            raise _validation_error("Exposure references unknown deployment or advisory")
        if (did, aid) in exp_keys:
            raise _validation_error("Duplicate exposure key in import")
        exp_keys.add((did, aid))
        pkg = _require_package(exp["package"], f"exposures[{idx}].package")
        ver = _require_version("plain", exp["version"], f"exposures[{idx}].version")
        oday = _require_int(exp["opened_day"], f"exposures[{idx}].opened_day", 0)
        fby = _require_int(exp["fix_by"], f"exposures[{idx}].fix_by", 0)
        migrated_exps.append(
            {
                "deployment_id": did,
                "advisory_id": aid,
                "ecosystem": "plain",
                "package": pkg,
                "version": ver,
                "opened_day": oday,
                "fix_by": fby,
            }
        )

    raw_plans = state["plans"]
    if not isinstance(raw_plans, list):
        raise _validation_error("plans must be a list")
    plan_days: set[int] = set()
    migrated_plans: list[dict[str, Any]] = []
    for idx, plan in enumerate(raw_plans):
        if not isinstance(plan, dict):
            raise _validation_error(f"plans[{idx}] must be an object")
        _require_exact_keys(plan, {"day", "slots", "upgrades"}, f"plans[{idx}]")
        pday = _require_int(plan["day"], f"plans[{idx}].day", 0)
        if pday in plan_days:
            raise _validation_error("Duplicate plan day in import")
        plan_days.add(pday)
        pslots = _require_int(plan["slots"], f"plans[{idx}].slots", 0, 1000)
        upgrades = plan["upgrades"]
        if not isinstance(upgrades, list) or len(upgrades) > pslots:
            raise _validation_error("Invalid upgrades list in import plan")
        migrated_upgrades: list[dict[str, str]] = []
        for uidx, u in enumerate(upgrades):
            if not isinstance(u, dict):
                raise _validation_error(f"plans[{idx}].upgrades[{uidx}] must be an object")
            _require_exact_keys(
                u, {"deployment_id", "package", "version"}, f"plans[{idx}].upgrades[{uidx}]"
            )
            udep = _require_id(u["deployment_id"], f"plans[{idx}].upgrades[{uidx}].deployment_id")
            upkg = _require_package(u["package"], f"plans[{idx}].upgrades[{uidx}].package")
            uver = _require_version("plain", u["version"], f"plans[{idx}].upgrades[{uidx}].version")
            migrated_upgrades.append(
                {
                    "deployment_id": udep,
                    "ecosystem": "plain",
                    "package": upkg,
                    "version": uver,
                }
            )
        migrated_plans.append({"day": pday, "slots": pslots, "upgrades": migrated_upgrades})

    _validate_idempotency_list(state["idempotency"])

    return {
        "highest_accepted_day": state["highest_accepted_day"],
        "teams": state["teams"],
        "role_tokens": state["role_tokens"],
        "used_tokens": state["used_tokens"],
        "deployments": migrated_deps,
        "releases": migrated_releases,
        "yanks": [],
        "freezes": [],
        "advisories": migrated_advs,
        "exposures": migrated_exps,
        "plans": migrated_plans,
        "idempotency": state["idempotency"],
    }


def _validate_v2(state: dict[str, Any]) -> dict[str, Any]:
    _require_exact_keys(
        state,
        {
            "highest_accepted_day",
            "teams",
            "role_tokens",
            "used_tokens",
            "deployments",
            "releases",
            "yanks",
            "freezes",
            "advisories",
            "exposures",
            "plans",
            "idempotency",
        },
        "import state",
    )
    team_ids, _ = _validate_common_auth_and_tokens(state)

    # Validate releases
    raw_releases = state["releases"]
    if not isinstance(raw_releases, list):
        raise _validation_error("releases must be a list")
    release_by_key: dict[tuple[str, str, tuple[Any, ...]], str] = {}
    for idx, rel in enumerate(raw_releases):
        if not isinstance(rel, dict):
            raise _validation_error(f"releases[{idx}] must be an object")
        _require_exact_keys(rel, {"ecosystem", "package", "version", "day"}, f"releases[{idx}]")
        eco = _require_ecosystem(rel["ecosystem"], f"releases[{idx}].ecosystem")
        pkg = _require_package(rel["package"], f"releases[{idx}].package")
        ver = _require_version(eco, rel["version"], f"releases[{idx}].version")
        _require_int(rel["day"], f"releases[{idx}].day", 0)
        key = (eco, pkg, parse_version(eco, ver))
        if key in release_by_key:
            raise _validation_error("Duplicate release in import")
        release_by_key[key] = ver

    # Validate yanks
    raw_yanks = state["yanks"]
    if not isinstance(raw_yanks, list):
        raise _validation_error("yanks must be a list")
    yank_keys: set[tuple[str, str, tuple[Any, ...]]] = set()
    for idx, ynk in enumerate(raw_yanks):
        if not isinstance(ynk, dict):
            raise _validation_error(f"yanks[{idx}] must be an object")
        _require_exact_keys(ynk, {"ecosystem", "package", "version", "day"}, f"yanks[{idx}]")
        eco = _require_ecosystem(ynk["ecosystem"], f"yanks[{idx}].ecosystem")
        pkg = _require_package(ynk["package"], f"yanks[{idx}].package")
        ver = _require_version(eco, ynk["version"], f"yanks[{idx}].version")
        _require_int(ynk["day"], f"yanks[{idx}].day", 0)
        key = (eco, pkg, parse_version(eco, ver))
        if key not in release_by_key:
            raise _validation_error("Yank references unreleased package version")
        if key in yank_keys:
            raise _validation_error("Duplicate yank in import")
        yank_keys.add(key)

    # Validate deployments
    raw_deps = state["deployments"]
    if not isinstance(raw_deps, list):
        raise _validation_error("deployments must be a list")
    dep_ids: set[str] = set()
    for idx, dep in enumerate(raw_deps):
        if not isinstance(dep, dict):
            raise _validation_error(f"deployments[{idx}] must be an object")
        _require_exact_keys(
            dep,
            {"deployment_id", "team_id", "criticality", "windows", "packages", "last_scan_day"},
            f"deployments[{idx}]",
        )
        did = _require_id(dep["deployment_id"], f"deployments[{idx}].deployment_id")
        tid = _require_id(dep["team_id"], f"deployments[{idx}].team_id")
        if did in dep_ids:
            raise _validation_error(f"Duplicate deployment_id: {did}")
        if tid not in team_ids:
            raise _validation_error(f"Unknown team_id {tid!r} in deployment")
        dep_ids.add(did)
        _require_int(dep["criticality"], f"deployments[{idx}].criticality", 1, 5)
        _require_windows(dep["windows"], f"deployments[{idx}].windows")
        if dep["last_scan_day"] is not None:
            _require_int(dep["last_scan_day"], f"deployments[{idx}].last_scan_day", 0)
        pkgs = dep["packages"]
        if not isinstance(pkgs, list):
            raise _validation_error(f"deployments[{idx}].packages must be a list")
        seen_p: set[tuple[str, str]] = set()
        for pidx, pitem in enumerate(pkgs):
            if not isinstance(pitem, dict):
                raise _validation_error(f"deployments[{idx}].packages[{pidx}] must be an object")
            _require_exact_keys(
                pitem,
                {"ecosystem", "package", "version"},
                f"deployments[{idx}].packages[{pidx}]",
            )
            eco = _require_ecosystem(
                pitem["ecosystem"], f"deployments[{idx}].packages[{pidx}].ecosystem"
            )
            pkg = _require_package(
                pitem["package"], f"deployments[{idx}].packages[{pidx}].package"
            )
            ver = _require_version(
                eco, pitem["version"], f"deployments[{idx}].packages[{pidx}].version"
            )
            if (eco, pkg) in seen_p:
                raise _validation_error("Duplicate package in deployment")
            if (eco, pkg, parse_version(eco, ver)) not in release_by_key:
                raise _validation_error("Deployment runs unreleased package version")
            seen_p.add((eco, pkg))

    # Validate freezes
    raw_freezes = state["freezes"]
    if not isinstance(raw_freezes, list):
        raise _validation_error("freezes must be a list")
    for idx, frz in enumerate(raw_freezes):
        if not isinstance(frz, dict):
            raise _validation_error(f"freezes[{idx}] must be an object")
        _require_exact_keys(frz, {"deployment_id", "from", "until", "day"}, f"freezes[{idx}]")
        did = _require_id(frz["deployment_id"], f"freezes[{idx}].deployment_id")
        if did not in dep_ids:
            raise _validation_error("Freeze references unknown deployment")
        fday = _require_int(frz["day"], f"freezes[{idx}].day", 0)
        ffrom = _require_int(frz["from"], f"freezes[{idx}].from", fday)
        _require_int(frz["until"], f"freezes[{idx}].until", ffrom)

    # Validate advisories
    raw_advs = state["advisories"]
    if not isinstance(raw_advs, list):
        raise _validation_error("advisories must be a list")
    adv_ids: set[str] = set()
    for idx, adv in enumerate(raw_advs):
        if not isinstance(adv, dict):
            raise _validation_error(f"advisories[{idx}] must be an object")
        _require_exact_keys(
            adv,
            {
                "advisory_id",
                "ecosystem",
                "package",
                "ranges",
                "severity",
                "likelihood",
                "published_day",
                "exploited_day",
            },
            f"advisories[{idx}]",
        )
        aid = _require_id(adv["advisory_id"], f"advisories[{idx}].advisory_id")
        if aid in adv_ids:
            raise _validation_error(f"Duplicate advisory_id: {aid}")
        adv_ids.add(aid)
        eco = _require_ecosystem(adv["ecosystem"], f"advisories[{idx}].ecosystem")
        _require_package(adv["package"], f"advisories[{idx}].package")
        _validate_ranges(eco, adv["ranges"], f"advisories[{idx}].ranges")
        _require_int(adv["severity"], f"advisories[{idx}].severity", 0, 100)
        _require_int(adv["likelihood"], f"advisories[{idx}].likelihood", 0, 1000)
        _require_int(adv["published_day"], f"advisories[{idx}].published_day", 0)
        if adv["exploited_day"] is not None:
            _require_int(adv["exploited_day"], f"advisories[{idx}].exploited_day", 0)

    # Validate exposures
    raw_exps = state["exposures"]
    if not isinstance(raw_exps, list):
        raise _validation_error("exposures must be a list")
    exp_keys: set[tuple[str, str]] = set()
    for idx, exp in enumerate(raw_exps):
        if not isinstance(exp, dict):
            raise _validation_error(f"exposures[{idx}] must be an object")
        _require_exact_keys(
            exp,
            {
                "deployment_id",
                "advisory_id",
                "ecosystem",
                "package",
                "version",
                "opened_day",
                "fix_by",
            },
            f"exposures[{idx}]",
        )
        did = _require_id(exp["deployment_id"], f"exposures[{idx}].deployment_id")
        aid = _require_id(exp["advisory_id"], f"exposures[{idx}].advisory_id")
        if did not in dep_ids or aid not in adv_ids:
            raise _validation_error("Exposure references unknown deployment or advisory")
        if (did, aid) in exp_keys:
            raise _validation_error("Duplicate exposure key in import")
        exp_keys.add((did, aid))
        eco = _require_ecosystem(exp["ecosystem"], f"exposures[{idx}].ecosystem")
        _require_package(exp["package"], f"exposures[{idx}].package")
        _require_version(eco, exp["version"], f"exposures[{idx}].version")
        _require_int(exp["opened_day"], f"exposures[{idx}].opened_day", 0)
        _require_int(exp["fix_by"], f"exposures[{idx}].fix_by", 0)

    # Validate plans
    raw_plans = state["plans"]
    if not isinstance(raw_plans, list):
        raise _validation_error("plans must be a list")
    plan_days: set[int] = set()
    for idx, plan in enumerate(raw_plans):
        if not isinstance(plan, dict):
            raise _validation_error(f"plans[{idx}] must be an object")
        _require_exact_keys(plan, {"day", "slots", "upgrades"}, f"plans[{idx}]")
        pday = _require_int(plan["day"], f"plans[{idx}].day", 0)
        if pday in plan_days:
            raise _validation_error("Duplicate plan day in import")
        plan_days.add(pday)
        pslots = _require_int(plan["slots"], f"plans[{idx}].slots", 0, 1000)
        upgrades = plan["upgrades"]
        if not isinstance(upgrades, list):
            raise _validation_error("Invalid upgrades list in import plan")
        for uidx, u in enumerate(upgrades):
            if not isinstance(u, dict):
                raise _validation_error(f"plans[{idx}].upgrades[{uidx}] must be an object")
            _require_exact_keys(
                u,
                {"deployment_id", "ecosystem", "package", "version"},
                f"plans[{idx}].upgrades[{uidx}]",
            )
            _require_id(u["deployment_id"], f"plans[{idx}].upgrades[{uidx}].deployment_id")
            eco = _require_ecosystem(
                u["ecosystem"], f"plans[{idx}].upgrades[{uidx}].ecosystem"
            )
            _require_package(u["package"], f"plans[{idx}].upgrades[{uidx}].package")
            _require_version(
                eco, u["version"], f"plans[{idx}].upgrades[{uidx}].version"
            )
        if upgrade_slot_cost(upgrades) > pslots:
            raise _validation_error("Plan upgrades exceed slots in import")

    _validate_idempotency_list(state["idempotency"])
    return state


def validate_import_document(raw_body: bytes) -> dict[str, Any]:
    """Strictly validate an exported state document (v1 or v2) and verify checksum."""
    doc = parse_strict_json_object(raw_body)
    _require_exact_keys(doc, {"format", "version", "state", "checksum"}, "import document")
    if not isinstance(doc["checksum"], str):
        raise _validation_error("Invalid checksum type")
    state = doc["state"]
    if not isinstance(state, dict):
        raise _validation_error("state must be an object")

    fmt = doc["format"]
    ver = doc["version"]
    if fmt == EXPORT_FORMAT and type(ver) is int and ver == EXPORT_VERSION:
        if doc["checksum"] != compute_export_checksum(state, _CHECKSUM_PREFIX):
            raise _validation_error("Export checksum mismatch")
        return _validate_v2(state)
    if fmt == EXPORT_FORMAT_V1 and type(ver) is int and ver == EXPORT_VERSION_V1:
        if doc["checksum"] != compute_export_checksum(state, _CHECKSUM_PREFIX_V1):
            raise _validation_error("Export checksum mismatch")
        return _validate_and_migrate_v1(state)

    raise _validation_error("Unsupported export format or version")
