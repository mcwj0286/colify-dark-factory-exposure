"""In-memory state, §4 check order, exposure engine, and SQLite coordination for Stage 2."""

from __future__ import annotations

import bisect
from collections import defaultdict
import json
import threading
from typing import Any, Callable

from app.domain import (
    Advisory,
    ApiError,
    CallerIdentity,
    Deployment,
    Exposure,
    FreezeRecord,
    IdempotencyRecord,
    PlanRecord,
    VersionKey,
    YankRecord,
    exposure_weight,
    fix_by_delta,
    parse_range_tuple,
    parse_version,
    upgrade_slot_cost,
    version_in_ranges,
)
from app.storage import SQLiteStorage
from app.validation import (
    EXPORT_FORMAT,
    EXPORT_VERSION,
    compute_export_checksum,
    validate_advisory_body,
    validate_change_body,
    validate_exploited_body,
    validate_exposures_query,
    validate_freeze_body,
    validate_idempotency_key,
    validate_import_document,
    validate_plan_body,
    validate_release_body,
    validate_reset_body,
    validate_scan_body,
    validate_tokens_body,
    validate_yank_body,
)


PlanFn = Callable[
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


def _json_str(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


class ExposureService:
    """Linearizable Stage 2 service coordinating in-memory indexes and SQLite persistence."""

    def __init__(self, db_path: str, plan_fn: PlanFn | None = None) -> None:
        self._lock = threading.RLock()
        self._storage = SQLiteStorage(db_path)
        if plan_fn is None:
            from app.planner import build_plan

            self._plan_fn: PlanFn = build_plan
        else:
            self._plan_fn = plan_fn

        self._highest_accepted_day: int = 0
        self._role_tokens: dict[str, str | None] = {"feed": None, "scanner": None, "ops": None}
        self._teams: dict[str, str] = {}
        self._active_tokens: dict[str, CallerIdentity] = {}
        self._used_tokens: set[str] = set()
        self._deployments: dict[str, Deployment] = {}
        self._deployments_by_pkg: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._releases: list[tuple[str, str, str, int]] = []
        self._release_by_key: dict[tuple[str, str, VersionKey], str] = {}
        self._releases_by_pkg: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._yanks: list[YankRecord] = []
        self._yanked_keys: dict[tuple[str, str, VersionKey], YankRecord] = {}
        self._yanked_by_pkg: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._freezes: list[FreezeRecord] = []
        self._advisories: dict[str, Advisory] = {}
        self._advisories_by_pkg: dict[tuple[str, str], list[Advisory]] = defaultdict(list)
        self._exposures: dict[tuple[str, str], Exposure] = {}
        self._exposures_by_dep: dict[str, set[str]] = defaultdict(set)
        self._sorted_exp_keys: list[tuple[str, str]] | None = None
        self._plans: dict[int, PlanRecord] = {}
        self._idempotency: dict[tuple[str, str], IdempotencyRecord] = {}

        self._load_from_storage()

    def close(self) -> None:
        with self._lock:
            self._storage.close()

    def _load_from_storage(self) -> None:
        loaded = self._storage.load_all()
        self._highest_accepted_day = loaded["highest_accepted_day"]
        self._role_tokens = loaded["role_tokens"]
        self._teams = loaded["teams"]
        self._used_tokens = loaded["used_tokens"]
        self._deployments = loaded["deployments"]
        self._releases = loaded["releases"]
        self._yanks = loaded["yanks"]
        self._freezes = loaded["freezes"]
        self._advisories = loaded["advisories"]
        self._exposures = loaded["exposures"]
        self._plans = loaded["plans"]
        self._idempotency = loaded["idempotency"]
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        self._active_tokens = {}
        for role in ("feed", "scanner", "ops"):
            tok = self._role_tokens.get(role)
            if tok is not None:
                self._active_tokens[tok] = CallerIdentity(caller_id=role, role=role)
        for tid, tok in self._teams.items():
            self._active_tokens[tok] = CallerIdentity(
                caller_id=f"team:{tid}", role="team", team_id=tid
            )

        self._deployments_by_pkg = defaultdict(set)
        for dep_id, dep in self._deployments.items():
            for pkg_key in dep.packages:
                self._deployments_by_pkg[pkg_key].add(dep_id)

        self._release_by_key = {}
        self._releases_by_pkg = defaultdict(list)
        for eco, pkg, ver, _ in self._releases:
            vkey = parse_version(eco, ver)
            self._release_by_key[(eco, pkg, vkey)] = ver
            self._releases_by_pkg[(eco, pkg)].append(ver)
        for (eco, pkg), vers in self._releases_by_pkg.items():
            vers.sort(key=lambda v, e=eco: parse_version(e, v))

        self._yanked_keys = {}
        self._yanked_by_pkg = defaultdict(list)
        for yank in self._yanks:
            vkey = parse_version(yank.ecosystem, yank.version)
            self._yanked_keys[(yank.ecosystem, yank.package, vkey)] = yank
            self._yanked_by_pkg[(yank.ecosystem, yank.package)].append(yank.version)

        self._advisories_by_pkg = defaultdict(list)
        for adv in self._advisories.values():
            self._advisories_by_pkg[(adv.ecosystem, adv.package)].append(adv)

        self._exposures_by_dep = defaultdict(set)
        for dep_id, adv_id in self._exposures:
            self._exposures_by_dep[dep_id].add(adv_id)
        self._sorted_exp_keys = None

    def _authenticate(self, auth_header: str | None) -> CallerIdentity:
        if not auth_header:
            raise ApiError(401, "unauthenticated", "Missing Authorization header")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
            raise ApiError(401, "unauthenticated", "Invalid Authorization header")
        caller = self._active_tokens.get(parts[1])
        if caller is None:
            raise ApiError(401, "unauthenticated", "Unknown bearer token")
        return caller

    def _authorize(self, caller: CallerIdentity, allowed_roles: tuple[str, ...]) -> None:
        if caller.role not in allowed_roles:
            raise ApiError(403, "forbidden", f"Role {caller.role!r} cannot call this endpoint")

    def _check_idempotency_or_prepare(
        self,
        caller: CallerIdentity,
        idem_key: str,
        path: str,
        canon: str,
    ) -> tuple[int, str] | None:
        existing = self._idempotency.get((caller.caller_id, idem_key))
        if existing is not None:
            if existing.path == path and existing.canonical_body == canon:
                return (existing.status, existing.response_body)
            raise ApiError(
                409,
                "idempotency_key_reuse",
                "Idempotency-Key reused with different path or request body",
            )
        return None

    def _record_refusal(
        self,
        caller: CallerIdentity,
        idem_key: str,
        path: str,
        canon_body: str,
        err: ApiError,
    ) -> tuple[int, str]:
        body = _json_str(err.to_dict())
        rec = IdempotencyRecord(
            caller_id=caller.caller_id,
            key=idem_key,
            path=path,
            canonical_body=canon_body,
            status=err.status,
            response_body=body,
        )
        self._storage.persist_idempotency_refusal(rec)
        self._idempotency[(caller.caller_id, idem_key)] = rec
        return err.status, body

    def _get_sorted_exposure_keys(self) -> list[tuple[str, str]]:
        if self._sorted_exp_keys is None:
            self._sorted_exp_keys = sorted(self._exposures.keys())
        return self._sorted_exp_keys

    # ------------------------------------------------------------------
    # Test / Lifecycle endpoints
    # ------------------------------------------------------------------

    def reset(self, raw_body: bytes) -> tuple[int, str]:
        data = validate_reset_body(raw_body)
        role_tokens: dict[str, str | None] = {
            "feed": data["feed_token"],
            "scanner": data["scanner_token"],
            "ops": data["ops_token"],
        }
        teams: dict[str, str] = {t["team_id"]: t["token"] for t in data["teams"]}
        used_tokens: set[str] = {
            data["feed_token"],
            data["scanner_token"],
            data["ops_token"],
            *teams.values(),
        }
        deployments: dict[str, Deployment] = {
            d["deployment_id"]: Deployment(
                deployment_id=d["deployment_id"],
                team_id=d["team_id"],
                criticality=d["criticality"],
                windows=list(d["windows"]),
            )
            for d in data["deployments"]
        }

        with self._lock:
            self._storage.replace_all(
                highest_accepted_day=0,
                role_tokens=role_tokens,
                teams=teams,
                used_tokens=used_tokens,
                deployments=deployments,
                releases=[],
                yanks=[],
                freezes=[],
                advisories={},
                exposures={},
                plans={},
                idempotency={},
            )
            self._highest_accepted_day = 0
            self._role_tokens = role_tokens
            self._teams = teams
            self._used_tokens = used_tokens
            self._deployments = deployments
            self._releases = []
            self._yanks = []
            self._freezes = []
            self._advisories = {}
            self._exposures = {}
            self._plans = {}
            self._idempotency = {}
            self._rebuild_indexes()
        return 204, ""

    def export_state(self) -> tuple[int, str]:
        with self._lock:
            state_obj = {
                "highest_accepted_day": self._highest_accepted_day,
                "role_tokens": dict(self._role_tokens),
                "teams": [
                    {"team_id": tid, "token": tok} for tid, tok in sorted(self._teams.items())
                ],
                "used_tokens": sorted(self._used_tokens),
                "deployments": [
                    dep.to_dict() for _, dep in sorted(self._deployments.items())
                ],
                "releases": [
                    {"ecosystem": eco, "package": pkg, "version": ver, "day": d}
                    for (eco, pkg, ver, d) in sorted(self._releases)
                ],
                "yanks": [
                    y.to_dict()
                    for y in sorted(
                        self._yanks,
                        key=lambda item: (item.ecosystem, item.package, item.version, item.day),
                    )
                ],
                "freezes": [f.to_dict() for f in self._freezes],
                "advisories": [
                    adv.to_dict() for _, adv in sorted(self._advisories.items())
                ],
                "exposures": [
                    {
                        "deployment_id": exp.deployment_id,
                        "advisory_id": exp.advisory_id,
                        "ecosystem": exp.ecosystem,
                        "package": exp.package,
                        "version": exp.version,
                        "opened_day": exp.opened_day,
                        "fix_by": exp.fix_by,
                    }
                    for _, exp in sorted(self._exposures.items())
                ],
                "plans": [plan.to_dict() for _, plan in sorted(self._plans.items())],
                "idempotency": [
                    {
                        "caller_id": rec.caller_id,
                        "key": rec.key,
                        "path": rec.path,
                        "canonical_body": rec.canonical_body,
                        "status": rec.status,
                        "response_body": rec.response_body,
                    }
                    for _, rec in sorted(self._idempotency.items())
                ],
            }
            doc = {
                "format": EXPORT_FORMAT,
                "version": EXPORT_VERSION,
                "state": state_obj,
                "checksum": compute_export_checksum(state_obj),
            }
            return 200, _json_str(doc)

    def import_state(self, raw_body: bytes) -> tuple[int, str]:
        state = validate_import_document(raw_body)
        highest_day = state["highest_accepted_day"]
        role_tokens = dict(state["role_tokens"])
        teams = {t["team_id"]: t["token"] for t in state["teams"]}
        used_tokens = set(state["used_tokens"])

        freezes = [
            FreezeRecord(
                deployment_id=f["deployment_id"],
                from_day=f["from"],
                until_day=f["until"],
                day=f["day"],
            )
            for f in state["freezes"]
        ]
        freezes_by_dep: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for frz in freezes:
            freezes_by_dep[frz.deployment_id].append((frz.from_day, frz.until_day))

        deployments = {
            d["deployment_id"]: Deployment(
                deployment_id=d["deployment_id"],
                team_id=d["team_id"],
                criticality=d["criticality"],
                windows=list(d["windows"]),
                packages={(p["ecosystem"], p["package"]): p["version"] for p in d["packages"]},
                last_scan_day=d["last_scan_day"],
                freezes=list(freezes_by_dep.get(d["deployment_id"], ())),
            )
            for d in state["deployments"]
        }
        releases = [
            (r["ecosystem"], r["package"], r["version"], r["day"])
            for r in state["releases"]
        ]
        yanks = [
            YankRecord(
                ecosystem=y["ecosystem"],
                package=y["package"],
                version=y["version"],
                day=y["day"],
            )
            for y in state["yanks"]
        ]
        advisories = {
            a["advisory_id"]: Advisory(
                advisory_id=a["advisory_id"],
                ecosystem=a["ecosystem"],
                package=a["package"],
                ranges=[dict(r) for r in a["ranges"]],
                range_tuples=[parse_range_tuple(a["ecosystem"], r) for r in a["ranges"]],
                severity=a["severity"],
                likelihood=a["likelihood"],
                published_day=a["published_day"],
                exploited_day=a["exploited_day"],
            )
            for a in state["advisories"]
        }
        exposures = {
            (e["deployment_id"], e["advisory_id"]): Exposure(
                deployment_id=e["deployment_id"],
                advisory_id=e["advisory_id"],
                ecosystem=e["ecosystem"],
                package=e["package"],
                version=e["version"],
                opened_day=e["opened_day"],
                fix_by=e["fix_by"],
            )
            for e in state["exposures"]
        }
        plans = {
            p["day"]: PlanRecord(
                day=p["day"],
                slots=p["slots"],
                upgrades=[dict(u) for u in p["upgrades"]],
            )
            for p in state["plans"]
        }
        idempotency = {
            (r["caller_id"], r["key"]): IdempotencyRecord(
                caller_id=r["caller_id"],
                key=r["key"],
                path=r["path"],
                canonical_body=r["canonical_body"],
                status=r["status"],
                response_body=r["response_body"],
            )
            for r in state["idempotency"]
        }

        with self._lock:
            self._storage.replace_all(
                highest_accepted_day=highest_day,
                role_tokens=role_tokens,
                teams=teams,
                used_tokens=used_tokens,
                deployments=deployments,
                releases=releases,
                yanks=yanks,
                freezes=freezes,
                advisories=advisories,
                exposures=exposures,
                plans=plans,
                idempotency=idempotency,
            )
            self._highest_accepted_day = highest_day
            self._role_tokens = role_tokens
            self._teams = teams
            self._used_tokens = used_tokens
            self._deployments = deployments
            self._releases = releases
            self._yanks = yanks
            self._freezes = freezes
            self._advisories = advisories
            self._exposures = exposures
            self._plans = plans
            self._idempotency = idempotency
            self._rebuild_indexes()
        return 204, ""

    # ------------------------------------------------------------------
    # Mutating endpoints (exact §4 check order + §12 idempotency)
    # ------------------------------------------------------------------

    def post_tokens(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_tokens_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/tokens", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/tokens",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            role = body.get("role")
            team_id = body.get("team_id")
            if team_id is not None and team_id not in self._teams:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/tokens",
                    canon,
                    ApiError(404, "not_found", f"Unknown team {team_id!r}"),
                )

            new_token = body["token"]
            if new_token in self._used_tokens:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/tokens",
                    canon,
                    ApiError(409, "token_taken", "Token is currently or historically in use"),
                )

            if role is not None:
                resp_obj = {"token": {"role": role, "day": day}}
                old_token = self._role_tokens[role]
            else:
                assert team_id is not None
                resp_obj = {"token": {"team_id": team_id, "day": day}}
                old_token = self._teams[team_id]

            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str(resp_obj)
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/tokens",
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_token_rotation(
                role=role,
                team_id=team_id,
                new_token=new_token,
                highest_day=new_highest,
                rec=rec,
            )

            if old_token is not None:
                self._active_tokens.pop(old_token, None)
            if role is not None:
                self._role_tokens[role] = new_token
                self._active_tokens[new_token] = CallerIdentity(caller_id=role, role=role)
            else:
                assert team_id is not None
                self._teams[team_id] = new_token
                self._active_tokens[new_token] = CallerIdentity(
                    caller_id=f"team:{team_id}", role="team", team_id=team_id
                )
            self._used_tokens.add(new_token)
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_releases(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_release_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/releases", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/releases",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            eco = body["ecosystem"]
            pkg = body["package"]
            ver = body["version"]
            vkey = parse_version(eco, ver)
            if (eco, pkg, vkey) in self._release_by_key:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/releases",
                    canon,
                    ApiError(409, "already_released", f"{eco}/{pkg} {ver} is already released"),
                )

            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str(
                {"release": {"ecosystem": eco, "package": pkg, "version": ver, "day": day}}
            )
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/releases",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_release(
                ecosystem=eco,
                package=pkg,
                version=ver,
                day=day,
                highest_day=new_highest,
                rec=rec,
            )

            self._releases.append((eco, pkg, ver, day))
            self._release_by_key[(eco, pkg, vkey)] = ver
            vers = self._releases_by_pkg[(eco, pkg)]
            vers.append(ver)
            vers.sort(key=lambda v, e=eco: parse_version(e, v))
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def post_yanks(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_yank_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/yanks", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/yanks",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            eco = body["ecosystem"]
            pkg = body["package"]
            ver = body["version"]
            vkey = parse_version(eco, ver)
            rel_ver = self._release_by_key.get((eco, pkg, vkey))
            if rel_ver is None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/yanks",
                    canon,
                    ApiError(409, "unknown_release", f"Unreleased package version {eco}/{pkg}@{ver}"),
                )

            if (eco, pkg, vkey) in self._yanked_keys:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/yanks",
                    canon,
                    ApiError(409, "already_yanked", f"{eco}/{pkg}@{rel_ver} is already yanked"),
                )

            yank = YankRecord(ecosystem=eco, package=pkg, version=rel_ver, day=day)
            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str({"yank": yank.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/yanks",
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_yank(yank=yank, highest_day=new_highest, rec=rec)

            self._yanks.append(yank)
            self._yanked_keys[(eco, pkg, vkey)] = yank
            self._yanked_by_pkg[(eco, pkg)].append(rel_ver)
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_advisories(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_advisory_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/advisories", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/advisories",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            adv_id = body["advisory_id"]
            if adv_id in self._advisories:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/advisories",
                    canon,
                    ApiError(409, "already_exists", f"Advisory {adv_id!r} already exists"),
                )

            eco = body["ecosystem"]
            pkg = body["package"]
            ranges = body["ranges"]
            range_tuples = [parse_range_tuple(eco, r) for r in ranges]
            severity = body["severity"]
            adv = Advisory(
                advisory_id=adv_id,
                ecosystem=eco,
                package=pkg,
                ranges=ranges,
                range_tuples=range_tuples,
                severity=severity,
                likelihood=body["likelihood"],
                published_day=day,
                exploited_day=None,
            )

            fix_by = day + fix_by_delta(severity)
            opened_exposures: list[Exposure] = []
            for dep_id in self._deployments_by_pkg.get((eco, pkg), ()):
                ver = self._deployments[dep_id].packages.get((eco, pkg))
                if ver is not None and version_in_ranges(parse_version(eco, ver), range_tuples):
                    opened_exposures.append(
                        Exposure(
                            deployment_id=dep_id,
                            advisory_id=adv_id,
                            ecosystem=eco,
                            package=pkg,
                            version=ver,
                            opened_day=day,
                            fix_by=fix_by,
                        )
                    )

            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str({"advisory": adv.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/advisories",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_advisory(
                advisory=adv,
                opened_exposures=opened_exposures,
                highest_day=new_highest,
                rec=rec,
            )

            self._advisories[adv_id] = adv
            self._advisories_by_pkg[(eco, pkg)].append(adv)
            if opened_exposures:
                for exp in opened_exposures:
                    self._exposures[(exp.deployment_id, exp.advisory_id)] = exp
                    self._exposures_by_dep[exp.deployment_id].add(exp.advisory_id)
                self._sorted_exp_keys = None
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def post_advisory_exploited(
        self,
        advisory_id: str,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        path = f"/advisories/{advisory_id}/exploited"
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            adv = self._advisories.get(advisory_id)
            if adv is None:
                raise ApiError(404, "not_found", f"Unknown advisory {advisory_id!r}")

            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_exploited_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, path, canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            if adv.exploited_day is not None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(409, "already_exploited", f"Advisory {advisory_id!r} already exploited"),
                )

            new_highest = max(self._highest_accepted_day, day)
            adv_dict = adv.to_dict()
            adv_dict["exploited_day"] = day
            resp_body = _json_str({"advisory": adv_dict})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path=path,
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_exploited(
                advisory_id=advisory_id,
                exploited_day=day,
                highest_day=new_highest,
                rec=rec,
            )

            adv.exploited_day = day
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_scan(
        self,
        deployment_id: str,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        path = f"/deployments/{deployment_id}/scans"
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("scanner",))
            dep = self._deployments.get(deployment_id)
            if dep is None:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")

            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_scan_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, path, canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            new_packages: dict[tuple[str, str], str] = {}
            for item in body["packages"]:
                eco = item["ecosystem"]
                pkg = item["package"]
                ver = item["version"]
                vkey = parse_version(eco, ver)
                if (eco, pkg, vkey) not in self._release_by_key:
                    return self._record_refusal(
                        caller,
                        idem_key,
                        path,
                        canon,
                        ApiError(409, "unknown_release", f"Unreleased package version {eco}/{pkg}@{ver}"),
                    )
                new_packages[(eco, pkg)] = ver

            old_adv_ids = set(self._exposures_by_dep.get(deployment_id, ()))
            next_exposures: dict[str, Exposure] = {}
            upserts: list[Exposure] = []
            for (eco, pkg), ver in new_packages.items():
                v_tuple = parse_version(eco, ver)
                for adv in self._advisories_by_pkg.get((eco, pkg), ()):
                    if version_in_ranges(v_tuple, adv.range_tuples):
                        existing_exp = self._exposures.get((deployment_id, adv.advisory_id))
                        if existing_exp is not None:
                            updated = Exposure(
                                deployment_id=deployment_id,
                                advisory_id=adv.advisory_id,
                                ecosystem=eco,
                                package=pkg,
                                version=ver,
                                opened_day=existing_exp.opened_day,
                                fix_by=existing_exp.fix_by,
                            )
                            next_exposures[adv.advisory_id] = updated
                            if existing_exp.version != ver:
                                upserts.append(updated)
                        else:
                            created = Exposure(
                                deployment_id=deployment_id,
                                advisory_id=adv.advisory_id,
                                ecosystem=eco,
                                package=pkg,
                                version=ver,
                                opened_day=day,
                                fix_by=day + fix_by_delta(adv.severity),
                            )
                            next_exposures[adv.advisory_id] = created
                            upserts.append(created)

            closed_adv_ids = [aid for aid in old_adv_ids if aid not in next_exposures]
            closed_keys = [(deployment_id, aid) for aid in closed_adv_ids]

            new_highest = max(self._highest_accepted_day, day)
            dep_snapshot = Deployment(
                deployment_id=dep.deployment_id,
                team_id=dep.team_id,
                criticality=dep.criticality,
                windows=list(dep.windows),
                packages=new_packages,
                last_scan_day=day,
                freezes=list(dep.freezes),
            )
            resp_body = _json_str({"deployment": dep_snapshot.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path=path,
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_scan(
                deployment_id=deployment_id,
                packages=new_packages,
                last_scan_day=day,
                closed_keys=closed_keys,
                upserted_exposures=upserts,
                highest_day=new_highest,
                rec=rec,
            )

            old_pkgs = dep.packages
            for old_pkg_key in old_pkgs:
                if old_pkg_key not in new_packages:
                    self._deployments_by_pkg[old_pkg_key].discard(deployment_id)
            for new_pkg_key in new_packages:
                self._deployments_by_pkg[new_pkg_key].add(deployment_id)

            dep.packages = new_packages
            dep.last_scan_day = day

            for aid in closed_adv_ids:
                self._exposures.pop((deployment_id, aid), None)
                self._exposures_by_dep[deployment_id].discard(aid)
            for exp in upserts:
                self._exposures[(deployment_id, exp.advisory_id)] = exp
                self._exposures_by_dep[deployment_id].add(exp.advisory_id)

            if closed_adv_ids or any(aid not in old_adv_ids for aid in next_exposures):
                self._sorted_exp_keys = None

            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_change(
        self,
        deployment_id: str,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        path = f"/deployments/{deployment_id}/changes"
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            dep = self._deployments.get(deployment_id)
            if dep is None:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")

            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_change_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, path, canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            new_crit = body.get("criticality", dep.criticality)
            new_windows = list(body["windows"]) if "windows" in body else list(dep.windows)
            new_highest = max(self._highest_accepted_day, day)

            dep_snapshot = Deployment(
                deployment_id=dep.deployment_id,
                team_id=dep.team_id,
                criticality=new_crit,
                windows=new_windows,
                packages=dep.packages,
                last_scan_day=dep.last_scan_day,
                freezes=list(dep.freezes),
            )
            resp_body = _json_str({"deployment": dep_snapshot.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path=path,
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_change(
                deployment_id=deployment_id,
                criticality=new_crit,
                windows=new_windows,
                highest_day=new_highest,
                rec=rec,
            )

            dep.criticality = new_crit
            dep.windows = new_windows
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_freeze(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_freeze_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/freezes", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/freezes",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            dep_id = body["deployment_id"]
            dep = self._deployments.get(dep_id)
            if dep is None or (caller.role == "team" and dep.team_id != caller.team_id):
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/freezes",
                    canon,
                    ApiError(404, "not_found", f"Unknown deployment {dep_id!r}"),
                )

            frz = FreezeRecord(
                deployment_id=dep_id,
                from_day=body["from"],
                until_day=body["until"],
                day=day,
            )
            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str({"freeze": frz.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/freezes",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_freeze(freeze=frz, highest_day=new_highest, rec=rec)

            self._freezes.append(frz)
            dep.freezes.append((frz.from_day, frz.until_day))
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def post_plan(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_plan_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/plans", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/plans",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            if day in self._plans:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/plans",
                    canon,
                    ApiError(409, "already_planned", f"Plan already exists for day {day}"),
                )

            slots = body["slots"]
            deployments_copy = {
                dep_id: {
                    "deployment_id": dep.deployment_id,
                    "team_id": dep.team_id,
                    "criticality": dep.criticality,
                    "windows": list(dep.windows),
                    "packages": dict(dep.packages),
                    "last_scan_day": dep.last_scan_day,
                    "freezes": list(dep.freezes),
                }
                for dep_id, dep in self._deployments.items()
            }
            releases_copy: dict[tuple[str, str], list[str]] = {}
            for key, vers in self._releases_by_pkg.items():
                eco, pkg = key
                non_yanked = [
                    v
                    for v in vers
                    if (eco, pkg, parse_version(eco, v)) not in self._yanked_keys
                ]
                if non_yanked:
                    releases_copy[key] = non_yanked

            advisories_copy = {
                adv_id: adv.to_dict() for adv_id, adv in self._advisories.items()
            }
            open_exposures_copy = [
                {
                    "deployment_id": exp.deployment_id,
                    "advisory_id": exp.advisory_id,
                    "ecosystem": exp.ecosystem,
                    "package": exp.package,
                    "version": exp.version,
                    "opened_day": exp.opened_day,
                    "fix_by": exp.fix_by,
                    "exploited": self._advisories[exp.advisory_id].exploited_day is not None,
                    "overdue": day > exp.fix_by,
                }
                for exp in self._exposures.values()
            ]
            history = {
                "past_plan_slots": sorted(
                    (p_day, p.slots) for p_day, p in self._plans.items()
                ),
                "yanked_releases": {
                    key: list(vers) for key, vers in self._yanked_by_pkg.items()
                },
            }

            upgrades = self._plan_fn(
                day,
                slots,
                deployments_copy,
                releases_copy,
                advisories_copy,
                open_exposures_copy,
                history,
            )
            normalized_upgrades = self._verify_plan_rules_3_and_4(day, slots, upgrades)

            plan_record = PlanRecord(day=day, slots=slots, upgrades=normalized_upgrades)
            new_highest = max(self._highest_accepted_day, day)
            resp_body = _json_str({"plan": plan_record.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/plans",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_plan(
                plan=plan_record,
                highest_day=new_highest,
                rec=rec,
            )

            self._plans[day] = plan_record
            self._highest_accepted_day = new_highest
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def _verify_plan_rules_3_and_4(
        self,
        day: int,
        slots: int,
        upgrades: Any,
    ) -> list[dict[str, str]]:
        if not isinstance(upgrades, list):
            raise RuntimeError("Planner must return a list of upgrades")

        day_mod = day % 7
        seen_triples: set[tuple[str, str, str]] = set()
        normalized: list[dict[str, str]] = []
        for idx, item in enumerate(upgrades):
            if not isinstance(item, dict) or set(item.keys()) != {
                "deployment_id",
                "ecosystem",
                "package",
                "version",
            }:
                raise RuntimeError(f"Invalid upgrade item at index {idx}")
            dep_id = item["deployment_id"]
            eco = item["ecosystem"]
            pkg = item["package"]
            target_ver = item["version"]
            if not (
                isinstance(dep_id, str)
                and isinstance(eco, str)
                and isinstance(pkg, str)
                and isinstance(target_ver, str)
            ):
                raise RuntimeError(f"Upgrade item types invalid at index {idx}")

            dep = self._deployments.get(dep_id)
            if dep is None or day_mod not in dep.windows or dep.is_frozen_on(day):
                raise RuntimeError(
                    f"Rule 3 violation: {dep_id!r} not eligible (window/freeze) on day {day}"
                )
            cur_ver = dep.packages.get((eco, pkg))
            if cur_ver is None:
                raise RuntimeError(f"Rule 3 violation: {dep_id!r} does not run {eco}/{pkg!r}")
            try:
                target_vkey = parse_version(eco, target_ver)
            except ValueError as exc:
                raise RuntimeError(f"Rule 3 violation: invalid version {target_ver!r}") from exc
            if (eco, pkg, target_vkey) not in self._release_by_key:
                raise RuntimeError(f"Rule 3 violation: {eco}/{pkg}@{target_ver} is not released")
            if (eco, pkg, target_vkey) in self._yanked_keys:
                raise RuntimeError(f"Rule 3 violation: {eco}/{pkg}@{target_ver} is yanked")
            if target_vkey <= parse_version(eco, cur_ver):
                raise RuntimeError(
                    f"Rule 3 violation: target {target_ver} not newer than {cur_ver}"
                )
            triple = (dep_id, eco, pkg)
            if triple in seen_triples:
                raise RuntimeError(f"Rule 3 violation: duplicate upgrade for {triple}")
            seen_triples.add(triple)
            normalized.append(
                {
                    "deployment_id": dep_id,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": target_ver,
                }
            )

        cost = upgrade_slot_cost(normalized)
        if cost > slots:
            raise RuntimeError(f"Planner slot cost {cost} > slots={slots}")

        if cost < slots:
            for exp in self._exposures.values():
                if (exp.deployment_id, exp.ecosystem, exp.package) in seen_triples:
                    continue
                dep = self._deployments[exp.deployment_id]
                if day_mod not in dep.windows or dep.is_frozen_on(day):
                    continue
                cur_ver = dep.packages.get((exp.ecosystem, exp.package))
                if cur_ver is None:
                    continue
                cur_t = parse_version(exp.ecosystem, cur_ver)
                adv = self._advisories[exp.advisory_id]
                for rel_ver in reversed(
                    self._releases_by_pkg.get((exp.ecosystem, exp.package), ())
                ):
                    rel_t = parse_version(exp.ecosystem, rel_ver)
                    if rel_t <= cur_t:
                        break
                    if (exp.ecosystem, exp.package, rel_t) in self._yanked_keys:
                        continue
                    if not version_in_ranges(rel_t, adv.range_tuples):
                        raise RuntimeError(
                            f"Rule 4 violation: skipped closable exposure ({exp.deployment_id}, {exp.advisory_id}) with spare slots"
                        )
        return normalized

    # ------------------------------------------------------------------
    # Read endpoints
    # ------------------------------------------------------------------

    def get_advisory(self, advisory_id: str, auth_header: str | None) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            adv = self._advisories.get(advisory_id)
            if adv is None:
                raise ApiError(404, "not_found", f"Unknown advisory {advisory_id!r}")
            return 200, _json_str({"advisory": adv.to_dict()})

    def get_deployment(self, deployment_id: str, auth_header: str | None) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            dep = self._deployments.get(deployment_id)
            if dep is None:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")
            if caller.role == "team" and dep.team_id != caller.team_id:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")
            return 200, _json_str({"deployment": dep.to_dict()})

    def get_exposures(
        self,
        auth_header: str | None,
        query_params: dict[str, list[str]],
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            dep_filter, eco_filter, limit, after_tuple = validate_exposures_query(query_params)

            if dep_filter is not None:
                dep = self._deployments.get(dep_filter)
                if dep is None or (caller.role == "team" and dep.team_id != caller.team_id):
                    raise ApiError(404, "not_found", f"Unknown deployment {dep_filter!r}")

                adv_ids = sorted(self._exposures_by_dep.get(dep_filter, ()))
                candidate_keys = [(dep_filter, aid) for aid in adv_ids]
                if after_tuple is not None:
                    start_idx = bisect.bisect_right(candidate_keys, after_tuple)
                    candidate_keys = candidate_keys[start_idx:]
            else:
                sorted_keys = self._get_sorted_exposure_keys()
                start_idx = 0
                if after_tuple is not None:
                    start_idx = bisect.bisect_right(sorted_keys, after_tuple)
                if caller.role == "ops":
                    candidate_keys = sorted_keys[start_idx:]
                else:
                    team_id = caller.team_id
                    candidate_keys = [
                        k
                        for k in sorted_keys[start_idx:]
                        if self._deployments[k[0]].team_id == team_id
                    ]

            if eco_filter is not None:
                candidate_keys = [
                    k for k in candidate_keys if self._exposures[k].ecosystem == eco_filter
                ]

            has_more = len(candidate_keys) > limit
            page_keys = candidate_keys[:limit]
            highest_day = self._highest_accepted_day
            items = [
                self._exposures[k].to_dict(
                    exploited=self._advisories[k[1]].exploited_day is not None,
                    highest_accepted_day=highest_day,
                )
                for k in page_keys
            ]
            return 200, _json_str({"exposures": items, "has_more": has_more})

    def get_summary(self, auth_header: str | None) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            d = self._highest_accepted_day
            open_count = len(self._exposures)
            overdue_count = 0
            exploited_open = 0
            total_risk = 0
            for exp in self._exposures.values():
                adv = self._advisories[exp.advisory_id]
                dep = self._deployments[exp.deployment_id]
                if d > exp.fix_by:
                    overdue_count += 1
                if adv.exploited_day is not None:
                    exploited_open += 1
                total_risk += exposure_weight(
                    criticality=dep.criticality,
                    severity=adv.severity,
                    exploited_day=adv.exploited_day,
                    fix_by=exp.fix_by,
                    day=d,
                )
            return 200, _json_str(
                {
                    "day": d,
                    "open_exposures": open_count,
                    "overdue": overdue_count,
                    "exploited_open": exploited_open,
                    "risk": total_risk,
                }
            )
