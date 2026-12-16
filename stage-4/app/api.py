"""Framework-agnostic HTTP request dispatcher for Exposure Stage 4."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, unquote

from app.dashboard import DASHBOARD_HTML
from app.domain import ApiError
from app.state import ExposureService


_ADV_EXPLOITED_RE = re.compile(r"^/advisories/([^/]+)/exploited\Z")
_ADV_AMENDMENTS_RE = re.compile(r"^/advisories/([^/]+)/amendments\Z")
_ADV_WITHDRAWAL_RE = re.compile(r"^/advisories/([^/]+)/withdrawal\Z")
_ADV_GET_RE = re.compile(r"^/advisories/([^/]+)\Z")
_DEP_SCANS_RE = re.compile(r"^/deployments/([^/]+)/scans\Z")
_DEP_GET_RE = re.compile(r"^/deployments/([^/]+)\Z")
_DEP_CHANGES_RE = re.compile(r"^/deployments/([^/]+)/changes\Z")


def _error_response(status: int, code: str, message: str) -> tuple[int, str]:
    payload = {"error": {"code": code, "message": message}}
    return status, json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _extract_headers(headers: list[tuple[str, str]]) -> tuple[str | None, list[str]]:
    auth_values: list[str] = []
    idem_values: list[str] = []
    for raw_name, raw_value in headers:
        name = raw_name.lower()
        if name == "authorization":
            auth_values.append(raw_value)
        elif name == "idempotency-key":
            idem_values.append(raw_value)
    if len(auth_values) > 1:
        raise ApiError(401, "unauthenticated", "Multiple Authorization headers")
    auth_header = auth_values[0] if auth_values else None
    return auth_header, idem_values


def handle_http_request(
    service: ExposureService,
    method: str,
    path: str,
    query_string: str,
    headers: list[tuple[str, str]],
    body: bytes,
) -> tuple[int, str, str]:
    """Route a single HTTP request and return (status, content_type, body)."""
    method_upper = method.upper()

    if method_upper == "GET" and path == "/health":
        return 200, "application/json", '{"status":"ok"}'

    if method_upper == "GET" and path == "/dashboard":
        return 200, "text/html; charset=utf-8", DASHBOARD_HTML

    status, resp_body = handle_request(service, method, path, query_string, headers, body)
    content_type = "" if status == 204 else "application/json"
    return status, content_type, resp_body


def handle_request(
    service: ExposureService,
    method: str,
    path: str,
    query_string: str,
    headers: list[tuple[str, str]],
    body: bytes,
) -> tuple[int, str]:
    """Route a single API request to ExposureService and return (status, body)."""
    method_upper = method.upper()

    if method_upper == "GET" and path == "/health":
        return 200, '{"status":"ok"}'

    if method_upper == "GET" and path == "/dashboard":
        return 200, DASHBOARD_HTML

    try:
        if method_upper == "POST" and path == "/_test/reset":
            return service.reset(body)
        if method_upper == "GET" and path == "/_test/export":
            return service.export_state()
        if method_upper == "POST" and path == "/_test/import":
            return service.import_state(body)

        auth_header, idem_values = _extract_headers(headers)

        if method_upper == "POST" and path == "/tokens":
            return service.post_tokens(auth_header, idem_values, body)
        if method_upper == "POST" and path == "/releases":
            return service.post_releases(auth_header, idem_values, body)
        if method_upper == "POST" and path == "/yanks":
            return service.post_yanks(auth_header, idem_values, body)
        if method_upper == "POST" and path == "/advisories":
            return service.post_advisories(auth_header, idem_values, body)
        if method_upper == "POST" and path == "/freezes":
            return service.post_freeze(auth_header, idem_values, body)
        if method_upper == "POST" and path == "/acceptances":
            return service.post_acceptance(auth_header, idem_values, body)
        if method_upper == "GET" and path == "/exposures":
            params = parse_qs(query_string, keep_blank_values=True, strict_parsing=False)
            return service.get_exposures(auth_header, params)
        if method_upper == "POST" and path == "/plans":
            return service.post_plan(auth_header, idem_values, body)
        if method_upper == "GET" and path == "/summary":
            params = parse_qs(query_string, keep_blank_values=True, strict_parsing=False)
            return service.get_summary(auth_header, params)

        if method_upper == "POST":
            m = _ADV_EXPLOITED_RE.match(path)
            if m is not None:
                return service.post_advisory_exploited(
                    unquote(m.group(1)), auth_header, idem_values, body
                )
            m = _ADV_AMENDMENTS_RE.match(path)
            if m is not None:
                return service.post_advisory_amendments(
                    unquote(m.group(1)), auth_header, idem_values, body
                )
            m = _ADV_WITHDRAWAL_RE.match(path)
            if m is not None:
                return service.post_advisory_withdrawal(
                    unquote(m.group(1)), auth_header, idem_values, body
                )
            m = _DEP_SCANS_RE.match(path)
            if m is not None:
                return service.post_scan(
                    unquote(m.group(1)), auth_header, idem_values, body
                )
            m = _DEP_CHANGES_RE.match(path)
            if m is not None:
                return service.post_change(
                    unquote(m.group(1)), auth_header, idem_values, body
                )

        if method_upper == "GET":
            m = _ADV_GET_RE.match(path)
            if m is not None:
                return service.get_advisory(unquote(m.group(1)), auth_header)
            m = _DEP_GET_RE.match(path)
            if m is not None:
                params = parse_qs(query_string, keep_blank_values=True, strict_parsing=False)
                return service.get_deployment(unquote(m.group(1)), auth_header, params)

        return _error_response(404, "not_found", f"Unknown endpoint {method_upper} {path}")
    except ApiError as exc:
        return exc.status, json.dumps(exc.to_dict(), separators=(",", ":"), ensure_ascii=False)
    except Exception as exc:
        return _error_response(500, "internal_error", f"Internal server error: {exc}")
