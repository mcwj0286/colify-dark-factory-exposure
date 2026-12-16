"""In-memory state, §4 check order, bitemporal moment engine, and SQLite coordination for Stage 4."""

from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, field
import json
import threading
from typing import Any, Callable

from app.domain import (
    AcceptanceRecord,
    Advisory,
    AdvisoryRevision,
    ApiError,
    CallerIdentity,
    Deployment,
    Exposure,
    ExposureEpisode,
    ExposureHistorySpan,
    FreezeRecord,
    IdempotencyRecord,
    ImportedBaseEpisode,
    PlanRecord,
    RangeTuple,
    ReleaseRecord,
    ScanHistoryEntry,
    SettingsHistoryEntry,
    VersionKey,
    YankRecord,
    compute_via,
    exposure_weight,
    fix_by_delta,
    parse_range_tuple,
    parse_version,
    upgrade_slot_cost,
    version_in_range,
    version_in_ranges,
)
from app.storage import SQLiteStorage
from app.validation import (
    EXPORT_FORMAT,
    EXPORT_VERSION,
    compute_export_checksum,
    validate_acceptance_body,
    validate_advisory_body,
    validate_amendment_body,
    validate_as_of_only_query,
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
    validate_summary_query,
    validate_tokens_body,
    validate_withdrawal_body,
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


@dataclass
class _DeploymentTimeline:
    has_scan: bool = False
    running: dict[tuple[str, str], str] = field(default_factory=dict)
    via: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    held: dict[str, ExposureEpisode] = field(default_factory=dict)
    episodes: list[ExposureEpisode] = field(default_factory=list)


class ExposureService:
    """Linearizable Stage 4 service coordinating bitemporal moment engine and SQLite persistence."""

    def __init__(self, db_path: str, plan_fn: PlanFn | None = None) -> None:
        self._lock = threading.RLock()
        self._storage = SQLiteStorage(db_path)
        if plan_fn is None:
            from app.planner import build_plan

            self._plan_fn: PlanFn = build_plan
        else:
            self._plan_fn = plan_fn

        self._highest_accepted_day: int = 0
        self._min_as_of_day: int = 0
        self._min_scan_day: int = 0
        self._min_known_day: int = 0
        self._seq: int = 0
        self._import_base_day: int | None = None
        self._day_advances: list[tuple[int, int]] = []
        self._day_advance_days: list[int] = []

        self._role_tokens: dict[str, str | None] = {"feed": None, "scanner": None, "ops": None}
        self._teams: dict[str, str] = {}
        self._active_tokens: dict[str, CallerIdentity] = {}
        self._used_tokens: set[str] = set()
        self._deployments: dict[str, Deployment] = {}
        self._sorted_dep_ids: list[str] = []
        self._deployments_by_pkg: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._releases: list[ReleaseRecord] = []
        self._release_by_key: dict[tuple[str, str, VersionKey], str] = {}
        self._releases_by_pkg: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._release_requires_by_key: dict[
            tuple[str, str, VersionKey], list[tuple[str, RangeTuple]]
        ] = {}
        self._yanks: list[YankRecord] = []
        self._yanked_keys: dict[tuple[str, str, VersionKey], YankRecord] = {}
        self._yanked_by_pkg: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._freezes: list[FreezeRecord] = []
        self._advisories: dict[str, Advisory] = {}
        self._advisories_by_pkg: dict[tuple[str, str], list[Advisory]] = defaultdict(list)
        self._acceptances: list[AcceptanceRecord] = []
        self._acceptances_by_pair: dict[tuple[str, str], list[AcceptanceRecord]] = defaultdict(list)
        self._accepted_deps: set[str] = set()
        self._exposures: dict[tuple[str, str], Exposure] = {}
        self._exposures_by_dep: dict[str, set[str]] = defaultdict(set)
        self._sorted_exp_keys: list[tuple[str, str]] | None = None
        self._via_by_dep: dict[str, dict[tuple[str, str], list[str]]] = {}
        self._plans: dict[int, PlanRecord] = {}
        self._idempotency: dict[tuple[str, str], IdempotencyRecord] = {}

        # Temporal history indexes
        self._settings_history: dict[str, list[SettingsHistoryEntry]] = defaultdict(list)
        self._settings_days: dict[str, list[int]] = defaultdict(list)
        self._scan_history: dict[str, list[ScanHistoryEntry]] = defaultdict(list)
        self._scan_days: dict[str, list[int]] = defaultdict(list)
        self._scan_moments: dict[str, list[tuple[int, int]]] = defaultdict(list)

        # Pre-import seed state (for v1/v2/v3 imports)
        self._imported_base_deployments: dict[str, dict[tuple[str, str], str]] = {}
        self._imported_base_episodes: list[ImportedBaseEpisode] = []
        self._imported_base_eps_by_dep: dict[str, list[ImportedBaseEpisode]] = defaultdict(list)
        self._imported_pre_spans: list[ExposureHistorySpan] = []
        self._imported_pre_spans_by_dep: dict[str, list[ExposureHistorySpan]] = defaultdict(list)

        # Per-deployment live moment timelines & query caches
        self._dep_timelines: dict[str, _DeploymentTimeline] = {}
        self._known_dep_cache: dict[tuple[str, int], list[ExposureEpisode]] = {}
        self._summary_cache: dict[tuple[int, int | None], dict[str, int]] = {}

        self._load_from_storage()

    def close(self) -> None:
        with self._lock:
            self._storage.close()

    def _get_requires_for_key(
        self, eco: str, pkg: str, vkey: VersionKey
    ) -> list[tuple[str, RangeTuple]]:
        return self._release_requires_by_key.get((eco, pkg, vkey), ())

    def _next_clock(self, req_day: int) -> tuple[int, int, tuple[int, int] | None]:
        prev_seq = self._seq
        new_seq = prev_seq + 1
        day_advance = (req_day, prev_seq) if req_day > self._highest_accepted_day else None
        new_highest = max(self._highest_accepted_day, req_day)
        return new_seq, new_highest, day_advance

    def _commit_clock(
        self,
        new_seq: int,
        new_highest: int,
        day_advance: tuple[int, int] | None,
    ) -> None:
        self._seq = new_seq
        self._highest_accepted_day = new_highest
        if day_advance is not None:
            self._day_advances.append(day_advance)
            self._day_advance_days.append(day_advance[0])
        self._summary_cache.clear()

    def _cutoff_seq(self, known: int | None) -> int | None:
        if known is None:
            return None
        idx = bisect.bisect_right(self._day_advance_days, known)
        if idx < len(self._day_advances):
            return self._day_advances[idx][1]
        return None

    def _load_from_storage(self) -> None:
        loaded = self._storage.load_all()
        self._highest_accepted_day = loaded["highest_accepted_day"]
        self._min_as_of_day = loaded["min_as_of_day"]
        self._min_scan_day = loaded["min_scan_day"]
        self._min_known_day = loaded["min_known_day"]
        self._seq = loaded["seq"]
        self._import_base_day = loaded["import_base_day"]
        self._day_advances = loaded["day_advances"]
        self._role_tokens = loaded["role_tokens"]
        self._teams = loaded["teams"]
        self._used_tokens = loaded["used_tokens"]
        self._deployments = loaded["deployments"]
        self._releases = loaded["releases"]
        self._yanks = loaded["yanks"]
        self._freezes = loaded["freezes"]
        self._advisories = loaded["advisories"]
        self._acceptances = loaded["acceptances"]
        self._plans = loaded["plans"]
        self._idempotency = loaded["idempotency"]
        self._imported_base_deployments = loaded["imported_base_deployments"]
        self._imported_base_episodes = loaded["imported_base_episodes"]
        self._imported_pre_spans = loaded["imported_pre_spans"]
        self._rebuild_indexes(
            settings_list=loaded["settings_history"],
            scan_list=loaded["scan_history"],
        )

    def _rebuild_indexes(
        self,
        *,
        settings_list: list[SettingsHistoryEntry],
        scan_list: list[ScanHistoryEntry],
    ) -> None:
        self._day_advance_days = [d for d, _ in self._day_advances]

        self._active_tokens = {}
        for role in ("feed", "scanner", "ops"):
            tok = self._role_tokens.get(role)
            if tok is not None:
                self._active_tokens[tok] = CallerIdentity(caller_id=role, role=role)
        for tid, tok in self._teams.items():
            self._active_tokens[tok] = CallerIdentity(
                caller_id=f"team:{tid}", role="team", team_id=tid
            )

        self._sorted_dep_ids = sorted(self._deployments.keys())
        self._deployments_by_pkg = defaultdict(set)
        for dep_id, dep in self._deployments.items():
            for pkg_key in dep.packages:
                self._deployments_by_pkg[pkg_key].add(dep_id)

        self._release_by_key = {}
        self._releases_by_pkg = defaultdict(list)
        self._release_requires_by_key = {}
        for rel in self._releases:
            vkey = parse_version(rel.ecosystem, rel.version)
            self._release_by_key[(rel.ecosystem, rel.package, vkey)] = rel.version
            self._releases_by_pkg[(rel.ecosystem, rel.package)].append(rel.version)
            self._release_requires_by_key[(rel.ecosystem, rel.package, vkey)] = [
                (r["package"], parse_range_tuple(rel.ecosystem, r["range"]))
                for r in rel.requires
            ]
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

        self._acceptances_by_pair = defaultdict(list)
        self._accepted_deps = set()
        for acc in self._acceptances:
            self._acceptances_by_pair[(acc.deployment_id, acc.advisory_id)].append(acc)
            self._accepted_deps.add(acc.deployment_id)

        self._settings_history = defaultdict(list)
        self._settings_days = defaultdict(list)
        for entry in sorted(settings_list, key=lambda e: (e.deployment_id, e.day, e.seq)):
            self._settings_history[entry.deployment_id].append(entry)
            self._settings_days[entry.deployment_id].append(entry.day)

        self._scan_history = defaultdict(list)
        self._scan_days = defaultdict(list)
        self._scan_moments = defaultdict(list)
        for entry in sorted(scan_list, key=lambda e: (e.deployment_id, e.day, e.seq)):
            self._scan_history[entry.deployment_id].append(entry)
            self._scan_days[entry.deployment_id].append(entry.day)
            self._scan_moments[entry.deployment_id].append((entry.day, entry.seq))

        self._imported_base_eps_by_dep = defaultdict(list)
        for ep in self._imported_base_episodes:
            self._imported_base_eps_by_dep[ep.deployment_id].append(ep)

        self._imported_pre_spans_by_dep = defaultdict(list)
        for sp in self._imported_pre_spans:
            self._imported_pre_spans_by_dep[sp.deployment_id].append(sp)

        self._exposures = {}
        self._exposures_by_dep = defaultdict(set)
        self._via_by_dep = {}
        self._dep_timelines = {}
        self._known_dep_cache = {}
        self._summary_cache = {}

        for dep_id in self._sorted_dep_ids:
            tl = self._build_timeline(dep_id, cutoff_seq=None)
            self._dep_timelines[dep_id] = tl
            self._sync_live_exposures_for_dep(dep_id, tl)

        self._sorted_exp_keys = None

    def _step_timeline(
        self,
        tl: _DeploymentTimeline,
        dep_id: str,
        day: int,
        seq: int,
        scan_entry: ScanHistoryEntry | None,
        adv_id: str | None,
        cutoff_seq: int | None,
    ) -> None:
        if scan_entry is not None:
            tl.has_scan = True
            tl.running = scan_entry.packages
            if scan_entry.via_cache is None:
                scan_entry.via_cache = compute_via(
                    scan_entry.packages, self._get_requires_for_key
                )
            tl.via = scan_entry.via_cache
            check_ids = {
                adv.advisory_id
                for pkg_key in tl.running
                for adv in self._advisories_by_pkg.get(pkg_key, ())
            }
            check_ids |= set(tl.held.keys())
        else:
            if not tl.has_scan or adv_id is None:
                return
            check_ids = {adv_id}

        parsed_cache: dict[tuple[str, str], VersionKey] = {}
        for aid in sorted(check_ids):
            adv = self._advisories[aid]
            pkg_key = (adv.ecosystem, adv.package)
            ver = tl.running.get(pkg_key)
            covering = adv.covering_at(day, seq, cutoff_seq) if ver is not None else None
            ep = tl.held.get(aid)
            if ver is None or covering is None:
                if ep is not None:
                    ep.closed_day = day
                    del tl.held[aid]
                continue
            vkey = parsed_cache.get(pkg_key)
            if vkey is None:
                vkey = parse_version(adv.ecosystem, ver)
                parsed_cache[pkg_key] = vkey
            if not version_in_ranges(vkey, covering[0]):
                if ep is not None:
                    ep.closed_day = day
                    del tl.held[aid]
                continue
            if ep is None:
                ep = ExposureEpisode(
                    deployment_id=dep_id,
                    advisory_id=aid,
                    ecosystem=adv.ecosystem,
                    package=adv.package,
                    opened_day=day,
                    closed_day=None,
                    changes=[],
                )
                tl.held[aid] = ep
                tl.episodes.append(ep)
            via_list = list(tl.via.get(pkg_key, ()))
            if ep.changes and ep.changes[-1][0] == day:
                ep.changes.pop()
            if not ep.changes or ep.changes[-1][1] != ver or ep.changes[-1][2] != via_list:
                ep.changes.append((day, ver, via_list))

    def _build_timeline(
        self, dep_id: str, cutoff_seq: int | None = None
    ) -> _DeploymentTimeline:
        tl = _DeploymentTimeline()
        ran_pkgs: set[tuple[str, str]] = set()

        if self._import_base_day is not None:
            base_day = self._import_base_day
            base_pkgs = self._imported_base_deployments.get(dep_id, {})
            dep = self._deployments[dep_id]
            # If the deployment was scanned before/at import, it has a running baseline
            has_prior_scan = bool(base_pkgs) or any(
                s.seq == 0 for s in self._scan_history.get(dep_id, ())
            ) or (dep.last_scan_day is not None and any(s.seq == 0 for s in self._scan_history.get(dep_id, ())))
            if has_prior_scan:
                tl.has_scan = True
                tl.running = dict(base_pkgs)
                tl.via = compute_via(tl.running, self._get_requires_for_key)
                ran_pkgs.update(tl.running.keys())
            for bep in self._imported_base_eps_by_dep.get(dep_id, ()):
                via_list = list(tl.via.get((bep.ecosystem, bep.package), ()))
                ep = ExposureEpisode(
                    deployment_id=dep_id,
                    advisory_id=bep.advisory_id,
                    ecosystem=bep.ecosystem,
                    package=bep.package,
                    opened_day=bep.opened_day,
                    closed_day=None,
                    changes=[(base_day, bep.version, via_list)],
                )
                tl.held[bep.advisory_id] = ep
                tl.episodes.append(ep)
                ran_pkgs.add((bep.ecosystem, bep.package))

        moments: list[tuple[int, int, ScanHistoryEntry | None, str | None]] = []
        for scan in self._scan_history.get(dep_id, ()):
            if scan.seq == 0:
                continue
            if cutoff_seq is not None and scan.seq > cutoff_seq:
                continue
            moments.append((scan.day, scan.seq, scan, None))
            ran_pkgs.update(scan.packages.keys())

        for pkg_key in ran_pkgs:
            for adv in self._advisories_by_pkg.get(pkg_key, ()):
                for rev in adv.revisions:
                    if rev.seq == 0:
                        continue
                    if cutoff_seq is not None and rev.seq > cutoff_seq:
                        continue
                    moments.append((rev.day, rev.seq, None, adv.advisory_id))
                if adv.withdrawn_day is not None and adv.withdrawn_seq:
                    if cutoff_seq is None or adv.withdrawn_seq <= cutoff_seq:
                        moments.append((adv.withdrawn_day, adv.withdrawn_seq, None, adv.advisory_id))

        moments.sort(key=lambda m: (m[0], m[1]))
        for m_day, m_seq, m_scan, m_adv_id in moments:
            if m_scan is None and not tl.has_scan:
                continue
            self._step_timeline(tl, dep_id, m_day, m_seq, m_scan, m_adv_id, cutoff_seq)

        return tl

    def _sync_live_exposures_for_dep(
        self, dep_id: str, tl: _DeploymentTimeline
    ) -> None:
        self._via_by_dep[dep_id] = tl.via
        old_aids = set(self._exposures_by_dep.get(dep_id, ()))
        new_aids = set(tl.held.keys())
        for aid in old_aids - new_aids:
            self._exposures.pop((dep_id, aid), None)
            self._exposures_by_dep[dep_id].discard(aid)
        for aid, ep in tl.held.items():
            ver = ep.changes[-1][1]
            adv = self._advisories[aid]
            fix_by = ep.opened_day + fix_by_delta(adv.severity)
            self._exposures[(dep_id, aid)] = Exposure(
                deployment_id=dep_id,
                advisory_id=aid,
                ecosystem=ep.ecosystem,
                package=ep.package,
                version=ver,
                opened_day=ep.opened_day,
                fix_by=fix_by,
            )
            self._exposures_by_dep[dep_id].add(aid)
        if old_aids != new_aids:
            self._sorted_exp_keys = None

    def _episodes_for_dep(
        self, dep_id: str, known: int | None, cutoff_seq: int | None
    ) -> list[ExposureEpisode]:
        if cutoff_seq is None or known is None:
            return self._dep_timelines[dep_id].episodes
        has_late_scan = any(
            s.seq > cutoff_seq and s.day <= known
            for s in self._scan_history.get(dep_id, ())
        )
        if not has_late_scan:
            return self._dep_timelines[dep_id].episodes
        cache_key = (dep_id, cutoff_seq)
        cached = self._known_dep_cache.get(cache_key)
        if cached is None:
            cached = self._build_timeline(dep_id, cutoff_seq=cutoff_seq).episodes
            if len(self._known_dep_cache) > 8192:
                self._known_dep_cache.clear()
            self._known_dep_cache[cache_key] = cached
        return cached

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
    # Temporal lookup helpers (`as_of`, `known`, `accepted_until`)
    # ------------------------------------------------------------------

    def _settings_at(
        self, dep_id: str, day: int, cutoff_seq: int | None = None
    ) -> tuple[int, list[int]]:
        days = self._settings_days.get(dep_id)
        if days:
            idx = bisect.bisect_right(days, day) - 1
            while idx >= 0:
                entry = self._settings_history[dep_id][idx]
                if cutoff_seq is None or entry.seq <= cutoff_seq:
                    return entry.criticality, entry.windows
                idx -= 1
        dep = self._deployments[dep_id]
        return dep.criticality, dep.windows

    def _scan_entry_at(
        self, dep_id: str, day: int, cutoff_seq: int | None = None
    ) -> ScanHistoryEntry | None:
        days = self._scan_days.get(dep_id)
        if not days:
            return None
        idx = bisect.bisect_right(days, day) - 1
        while idx >= 0:
            entry = self._scan_history[dep_id][idx]
            if cutoff_seq is None or entry.seq <= cutoff_seq:
                return entry
            idx -= 1
        return None

    def _via_at(
        self, dep_id: str, day: int, cutoff_seq: int | None = None
    ) -> dict[tuple[str, str], list[str]]:
        entry = self._scan_entry_at(dep_id, day, cutoff_seq=cutoff_seq)
        if entry is None:
            return {}
        if entry.via_cache is None:
            entry.via_cache = compute_via(entry.packages, self._get_requires_for_key)
        return entry.via_cache

    def _accepted_until(
        self,
        dep_id: str,
        adv_id: str,
        read_day: int,
        cutoff_seq: int | None = None,
    ) -> int | None:
        accs = self._acceptances_by_pair.get((dep_id, adv_id))
        if not accs:
            return None
        best: int | None = None
        for acc in accs:
            if cutoff_seq is not None and acc.seq > cutoff_seq:
                continue
            if acc.from_day <= read_day <= acc.until_day:
                if best is None or acc.until_day > best:
                    best = acc.until_day
        return best

    def _is_exploited_on(
        self, adv: Advisory, read_day: int, cutoff_seq: int | None = None
    ) -> bool:
        if adv.exploited_day is None or adv.exploited_day > read_day:
            return False
        if cutoff_seq is not None:
            if adv.exploited_seq is None or adv.exploited_seq > cutoff_seq:
                return False
        return True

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
        settings_history = [
            SettingsHistoryEntry(
                deployment_id=dep.deployment_id,
                day=0,
                seq=0,
                criticality=dep.criticality,
                windows=list(dep.windows),
            )
            for dep in deployments.values()
        ]

        with self._lock:
            self._storage.replace_all(
                highest_accepted_day=0,
                min_as_of_day=0,
                min_scan_day=0,
                min_known_day=0,
                seq=0,
                import_base_day=None,
                day_advances=[],
                role_tokens=role_tokens,
                teams=teams,
                used_tokens=used_tokens,
                deployments=deployments,
                releases=[],
                yanks=[],
                freezes=[],
                advisories={},
                acceptances=[],
                plans={},
                idempotency={},
                settings_history=settings_history,
                scan_history=[],
                imported_base_deployments={},
                imported_base_episodes=[],
                imported_pre_spans=[],
            )
            self._highest_accepted_day = 0
            self._min_as_of_day = 0
            self._min_scan_day = 0
            self._min_known_day = 0
            self._seq = 0
            self._import_base_day = None
            self._day_advances = []
            self._role_tokens = role_tokens
            self._teams = teams
            self._used_tokens = used_tokens
            self._deployments = deployments
            self._releases = []
            self._yanks = []
            self._freezes = []
            self._advisories = {}
            self._acceptances = []
            self._plans = {}
            self._idempotency = {}
            self._imported_base_deployments = {}
            self._imported_base_episodes = []
            self._imported_pre_spans = []
            self._rebuild_indexes(
                settings_list=settings_history,
                scan_list=[],
            )
        return 204, ""

    def export_state(self) -> tuple[int, str]:
        with self._lock:
            settings_list = [
                {
                    "deployment_id": entry.deployment_id,
                    "day": entry.day,
                    "seq": entry.seq,
                    "criticality": entry.criticality,
                    "windows": list(entry.windows),
                }
                for dep_id in sorted(self._settings_history)
                for entry in self._settings_history[dep_id]
            ]
            scan_list = [
                {
                    "deployment_id": entry.deployment_id,
                    "day": entry.day,
                    "seq": entry.seq,
                    "packages": [
                        {"ecosystem": eco, "package": pkg, "version": entry.packages[(eco, pkg)]}
                        for eco, pkg in sorted(entry.packages)
                    ],
                }
                for dep_id in sorted(self._scan_history)
                for entry in self._scan_history[dep_id]
            ]
            adv_list = [
                {
                    **adv.to_dict(),
                    "published_seq": adv.published_seq,
                    "exploited_seq": adv.exploited_seq,
                    "withdrawn_seq": adv.withdrawn_seq,
                    "revisions": [
                        {
                            "day": rev.day,
                            "seq": rev.seq,
                            "ranges": [dict(r) for r in rev.ranges],
                            "severity": rev.severity,
                        }
                        for rev in adv.revisions
                    ],
                }
                for _, adv in sorted(self._advisories.items())
            ]
            base_deps_list = [
                {
                    "deployment_id": did,
                    "packages": [
                        {"ecosystem": eco, "package": pkg, "version": pkgs[(eco, pkg)]}
                        for eco, pkg in sorted(pkgs)
                    ],
                }
                for did, pkgs in sorted(self._imported_base_deployments.items())
            ]
            base_eps_list = [
                {
                    "deployment_id": ep.deployment_id,
                    "advisory_id": ep.advisory_id,
                    "ecosystem": ep.ecosystem,
                    "package": ep.package,
                    "version": ep.version,
                    "opened_day": ep.opened_day,
                }
                for ep in sorted(
                    self._imported_base_episodes,
                    key=lambda item: (item.deployment_id, item.advisory_id),
                )
            ]
            pre_spans_list = [
                {
                    "deployment_id": sp.deployment_id,
                    "advisory_id": sp.advisory_id,
                    "ecosystem": sp.ecosystem,
                    "package": sp.package,
                    "version": sp.version,
                    "opened_day": sp.opened_day,
                    "fix_by": sp.fix_by,
                    "valid_from_day": sp.valid_from_day,
                    "valid_until_day": sp.valid_until_day,
                }
                for sp in self._imported_pre_spans
            ]
            state_obj = {
                "highest_accepted_day": self._highest_accepted_day,
                "min_as_of_day": self._min_as_of_day,
                "min_scan_day": self._min_scan_day,
                "min_known_day": self._min_known_day,
                "seq": self._seq,
                "day_advances": [
                    {"day": d, "prev_seq": s} for d, s in self._day_advances
                ],
                "import_base_day": self._import_base_day,
                "role_tokens": dict(self._role_tokens),
                "teams": [
                    {"team_id": tid, "token": tok} for tid, tok in sorted(self._teams.items())
                ],
                "used_tokens": sorted(self._used_tokens),
                "deployments": [
                    dep.to_dict() for _, dep in sorted(self._deployments.items())
                ],
                "releases": [
                    rel.to_dict()
                    for rel in sorted(
                        self._releases,
                        key=lambda r: (r.ecosystem, r.package, r.version, r.day),
                    )
                ],
                "yanks": [
                    y.to_dict()
                    for y in sorted(
                        self._yanks,
                        key=lambda item: (item.ecosystem, item.package, item.version, item.day),
                    )
                ],
                "freezes": [f.to_dict() for f in self._freezes],
                "advisories": adv_list,
                "acceptances": [
                    {**acc.to_dict(), "seq": acc.seq} for acc in self._acceptances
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
                "deployment_settings_history": settings_list,
                "deployment_scan_history": scan_list,
                "imported_base_deployments": base_deps_list,
                "imported_base_episodes": base_eps_list,
                "imported_pre_spans": pre_spans_list,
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
        min_as_of_day = state["min_as_of_day"]
        min_scan_day = state["min_scan_day"]
        min_known_day = state["min_known_day"]
        seq = state["seq"]
        import_base_day = state["import_base_day"]
        day_advances = [(e["day"], e["prev_seq"]) for e in state["day_advances"]]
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
            ReleaseRecord(
                ecosystem=r["ecosystem"],
                package=r["package"],
                version=r["version"],
                day=r["day"],
                requires=[
                    {"package": req["package"], "range": dict(req["range"])}
                    for req in r["requires"]
                ],
            )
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
                published_seq=a["published_seq"],
                exploited_seq=a["exploited_seq"],
                amended_day=a["amended_day"],
                withdrawn_day=a["withdrawn_day"],
                withdrawn_seq=a["withdrawn_seq"],
                revisions=[
                    AdvisoryRevision(
                        advisory_id=a["advisory_id"],
                        day=rev["day"],
                        seq=rev["seq"],
                        ranges=[dict(r) for r in rev["ranges"]],
                        range_tuples=[
                            parse_range_tuple(a["ecosystem"], r) for r in rev["ranges"]
                        ],
                        severity=rev["severity"],
                    )
                    for rev in a["revisions"]
                ],
            )
            for a in state["advisories"]
        }
        acceptances = [
            AcceptanceRecord(
                deployment_id=acc["deployment_id"],
                advisory_id=acc["advisory_id"],
                from_day=acc["from"],
                until_day=acc["until"],
                seq=acc["seq"],
            )
            for acc in state["acceptances"]
        ]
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
        settings_history = [
            SettingsHistoryEntry(
                deployment_id=s["deployment_id"],
                day=s["day"],
                seq=s["seq"],
                criticality=s["criticality"],
                windows=list(s["windows"]),
            )
            for s in state["deployment_settings_history"]
        ]
        scan_history = [
            ScanHistoryEntry(
                deployment_id=s["deployment_id"],
                day=s["day"],
                seq=s["seq"],
                packages={(p["ecosystem"], p["package"]): p["version"] for p in s["packages"]},
            )
            for s in state["deployment_scan_history"]
        ]
        imported_base_deployments = {
            d["deployment_id"]: {(p["ecosystem"], p["package"]): p["version"] for p in d["packages"]}
            for d in state["imported_base_deployments"]
        }
        imported_base_episodes = [
            ImportedBaseEpisode(
                deployment_id=ep["deployment_id"],
                advisory_id=ep["advisory_id"],
                ecosystem=ep["ecosystem"],
                package=ep["package"],
                version=ep["version"],
                opened_day=ep["opened_day"],
            )
            for ep in state["imported_base_episodes"]
        ]
        imported_pre_spans = [
            ExposureHistorySpan(
                span_id=idx,
                deployment_id=sp["deployment_id"],
                advisory_id=sp["advisory_id"],
                ecosystem=sp["ecosystem"],
                package=sp["package"],
                version=sp["version"],
                opened_day=sp["opened_day"],
                fix_by=sp["fix_by"],
                valid_from_day=sp["valid_from_day"],
                valid_until_day=sp["valid_until_day"],
            )
            for idx, sp in enumerate(state["imported_pre_spans"], start=1)
        ]

        with self._lock:
            self._storage.replace_all(
                highest_accepted_day=highest_day,
                min_as_of_day=min_as_of_day,
                min_scan_day=min_scan_day,
                min_known_day=min_known_day,
                seq=seq,
                import_base_day=import_base_day,
                day_advances=day_advances,
                role_tokens=role_tokens,
                teams=teams,
                used_tokens=used_tokens,
                deployments=deployments,
                releases=releases,
                yanks=yanks,
                freezes=freezes,
                advisories=advisories,
                acceptances=acceptances,
                plans=plans,
                idempotency=idempotency,
                settings_history=settings_history,
                scan_history=scan_history,
                imported_base_deployments=imported_base_deployments,
                imported_base_episodes=imported_base_episodes,
                imported_pre_spans=imported_pre_spans,
            )
            self._highest_accepted_day = highest_day
            self._min_as_of_day = min_as_of_day
            self._min_scan_day = min_scan_day
            self._min_known_day = min_known_day
            self._seq = seq
            self._import_base_day = import_base_day
            self._day_advances = day_advances
            self._role_tokens = role_tokens
            self._teams = teams
            self._used_tokens = used_tokens
            self._deployments = deployments
            self._releases = releases
            self._yanks = yanks
            self._freezes = freezes
            self._advisories = advisories
            self._acceptances = acceptances
            self._plans = plans
            self._idempotency = idempotency
            self._imported_base_deployments = imported_base_deployments
            self._imported_base_episodes = imported_base_episodes
            self._imported_pre_spans = imported_pre_spans
            self._rebuild_indexes(
                settings_list=settings_history,
                scan_list=scan_history,
            )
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

            new_seq, new_highest, day_advance = self._next_clock(day)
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
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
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
            self._commit_clock(new_seq, new_highest, day_advance)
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

            release = ReleaseRecord(
                ecosystem=eco,
                package=pkg,
                version=ver,
                day=day,
                requires=body["requires"],
            )
            new_seq, new_highest, day_advance = self._next_clock(day)
            resp_body = _json_str({"release": release.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/releases",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_release(
                release=release,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._releases.append(release)
            self._release_by_key[(eco, pkg, vkey)] = ver
            self._release_requires_by_key[(eco, pkg, vkey)] = [
                (r["package"], parse_range_tuple(eco, r["range"])) for r in release.requires
            ]
            vers = self._releases_by_pkg[(eco, pkg)]
            vers.append(ver)
            vers.sort(key=lambda v, e=eco: parse_version(e, v))
            self._commit_clock(new_seq, new_highest, day_advance)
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
                    ApiError(
                        409, "unknown_release", f"Unreleased package version {eco}/{pkg}@{ver}"
                    ),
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
            new_seq, new_highest, day_advance = self._next_clock(day)
            resp_body = _json_str({"yank": yank.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/yanks",
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_yank(
                yank=yank,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._yanks.append(yank)
            self._yanked_keys[(eco, pkg, vkey)] = yank
            self._yanked_by_pkg[(eco, pkg)].append(rel_ver)
            self._commit_clock(new_seq, new_highest, day_advance)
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

            new_seq, new_highest, day_advance = self._next_clock(day)
            eco = body["ecosystem"]
            pkg = body["package"]
            ranges = body["ranges"]
            range_tuples = [parse_range_tuple(eco, r) for r in ranges]
            severity = body["severity"]
            rev = AdvisoryRevision(
                advisory_id=adv_id,
                day=day,
                seq=new_seq,
                ranges=ranges,
                range_tuples=range_tuples,
                severity=severity,
            )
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
                published_seq=new_seq,
                exploited_seq=None,
                amended_day=None,
                withdrawn_day=None,
                withdrawn_seq=None,
                revisions=[rev],
            )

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
                revision=rev,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._advisories[adv_id] = adv
            self._advisories_by_pkg[(eco, pkg)].append(adv)
            for dep_id in list(self._deployments_by_pkg.get((eco, pkg), ())):
                tl = self._dep_timelines[dep_id]
                self._step_timeline(tl, dep_id, day, new_seq, None, adv_id, None)
                self._sync_live_exposures_for_dep(dep_id, tl)
            self._commit_clock(new_seq, new_highest, day_advance)
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def post_advisory_amendments(
        self,
        advisory_id: str,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        path = f"/advisories/{advisory_id}/amendments"
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            adv = self._advisories.get(advisory_id)
            if adv is None:
                raise ApiError(404, "not_found", f"Unknown advisory {advisory_id!r}")

            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_amendment_body(adv.ecosystem, raw_body)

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

            if adv.withdrawn_day is not None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(409, "withdrawn", f"Advisory {advisory_id!r} is withdrawn"),
                )

            new_seq, new_highest, day_advance = self._next_clock(day)
            new_ranges = body.get("ranges", adv.ranges)
            new_range_tuples = (
                [parse_range_tuple(adv.ecosystem, r) for r in new_ranges]
                if "ranges" in body
                else adv.range_tuples
            )
            new_severity = body.get("severity", adv.severity)
            rev = AdvisoryRevision(
                advisory_id=advisory_id,
                day=day,
                seq=new_seq,
                ranges=[dict(r) for r in new_ranges],
                range_tuples=new_range_tuples,
                severity=new_severity,
            )

            adv_snapshot = Advisory(
                advisory_id=adv.advisory_id,
                ecosystem=adv.ecosystem,
                package=adv.package,
                ranges=[dict(r) for r in new_ranges],
                range_tuples=new_range_tuples,
                severity=new_severity,
                likelihood=adv.likelihood,
                published_day=adv.published_day,
                exploited_day=adv.exploited_day,
                amended_day=day,
                withdrawn_day=adv.withdrawn_day,
            )
            resp_body = _json_str({"advisory": adv_snapshot.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path=path,
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_amendment(
                advisory_id=advisory_id,
                ranges=new_ranges,
                severity=new_severity,
                amended_day=day,
                revision=rev,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            adv.ranges = [dict(r) for r in new_ranges]
            adv.range_tuples = new_range_tuples
            adv.severity = new_severity
            adv.amended_day = day
            adv.revisions.append(rev)

            affected_deps = set(
                self._deployments_by_pkg.get((adv.ecosystem, adv.package), ())
            ) | {did for (did, aid) in self._exposures if aid == advisory_id}
            for dep_id in affected_deps:
                tl = self._dep_timelines[dep_id]
                self._step_timeline(tl, dep_id, day, new_seq, None, advisory_id, None)
                self._sync_live_exposures_for_dep(dep_id, tl)

            self._commit_clock(new_seq, new_highest, day_advance)
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

    def post_advisory_withdrawal(
        self,
        advisory_id: str,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        path = f"/advisories/{advisory_id}/withdrawal"
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("feed",))
            adv = self._advisories.get(advisory_id)
            if adv is None:
                raise ApiError(404, "not_found", f"Unknown advisory {advisory_id!r}")

            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_withdrawal_body(raw_body)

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

            if adv.withdrawn_day is not None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(409, "withdrawn", f"Advisory {advisory_id!r} is withdrawn"),
                )

            new_seq, new_highest, day_advance = self._next_clock(day)
            adv_dict = adv.to_dict()
            adv_dict["withdrawn_day"] = day
            resp_body = _json_str({"advisory": adv_dict})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path=path,
                canonical_body=canon,
                status=200,
                response_body=resp_body,
            )
            self._storage.persist_withdrawal(
                advisory_id=advisory_id,
                withdrawn_day=day,
                withdrawn_seq=new_seq,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            adv.withdrawn_day = day
            adv.withdrawn_seq = new_seq
            affected_deps = [did for (did, aid) in list(self._exposures) if aid == advisory_id]
            for dep_id in affected_deps:
                tl = self._dep_timelines[dep_id]
                self._step_timeline(tl, dep_id, day, new_seq, None, advisory_id, None)
                self._sync_live_exposures_for_dep(dep_id, tl)

            self._commit_clock(new_seq, new_highest, day_advance)
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 200, resp_body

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

            if adv.withdrawn_day is not None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(409, "withdrawn", f"Advisory {advisory_id!r} is withdrawn"),
                )

            if adv.exploited_day is not None:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(409, "already_exploited", f"Advisory {advisory_id!r} already exploited"),
                )

            since = body.get("since")
            if since is not None and since < adv.published_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(
                        409,
                        "before_publication",
                        f"since {since} < published_day {adv.published_day}",
                    ),
                )

            exploited_day = since if since is not None else day
            new_seq, new_highest, day_advance = self._next_clock(day)
            adv_dict = adv.to_dict()
            adv_dict["exploited_day"] = exploited_day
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
                exploited_day=exploited_day,
                exploited_seq=new_seq,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            adv.exploited_day = exploited_day
            adv.exploited_seq = new_seq
            self._commit_clock(new_seq, new_highest, day_advance)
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
            min_allowed = max(self._highest_accepted_day - 14, self._min_scan_day)
            if day < min_allowed:
                return self._record_refusal(
                    caller,
                    idem_key,
                    path,
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < minimum allowed scan day {min_allowed}",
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
                        ApiError(
                            409, "unknown_release", f"Unreleased package version {eco}/{pkg}@{ver}"
                        ),
                    )
                new_packages[(eco, pkg)] = ver

            new_seq, new_highest, day_advance = self._next_clock(day)
            scan_entry = ScanHistoryEntry(
                deployment_id=deployment_id,
                day=day,
                seq=new_seq,
                packages=new_packages,
            )

            existing_scans = self._scan_history[deployment_id]
            existing_moments = self._scan_moments[deployment_id]
            moment = (day, new_seq)
            insert_idx = bisect.bisect_right(existing_moments, moment)

            # Determine latest scan overall after inserting this scan
            if insert_idx == len(existing_scans):
                current_packages = new_packages
                new_last_scan_day = day
            else:
                latest_scan = existing_scans[-1]
                current_packages = latest_scan.packages
                new_last_scan_day = latest_scan.day

            dep_snapshot = Deployment(
                deployment_id=dep.deployment_id,
                team_id=dep.team_id,
                criticality=dep.criticality,
                windows=list(dep.windows),
                packages=current_packages,
                last_scan_day=new_last_scan_day,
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
                scan_day=day,
                scan_seq=new_seq,
                scan_packages=new_packages,
                current_packages=current_packages,
                last_scan_day=new_last_scan_day,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            old_pkgs = dep.packages
            if current_packages is not old_pkgs:
                for old_pkg_key in old_pkgs:
                    if old_pkg_key not in current_packages:
                        self._deployments_by_pkg[old_pkg_key].discard(deployment_id)
                for new_pkg_key in current_packages:
                    self._deployments_by_pkg[new_pkg_key].add(deployment_id)

            dep.packages = current_packages
            dep.last_scan_day = new_last_scan_day

            self._scan_moments[deployment_id].insert(insert_idx, moment)
            self._scan_days[deployment_id].insert(insert_idx, day)
            self._scan_history[deployment_id].insert(insert_idx, scan_entry)

            if day >= self._highest_accepted_day and insert_idx == len(existing_scans) - 1:
                tl = self._dep_timelines[deployment_id]
                self._step_timeline(tl, deployment_id, day, new_seq, scan_entry, None, None)
            else:
                tl = self._build_timeline(deployment_id, cutoff_seq=None)
                self._dep_timelines[deployment_id] = tl
            self._sync_live_exposures_for_dep(deployment_id, tl)

            self._commit_clock(new_seq, new_highest, day_advance)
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
            new_seq, new_highest, day_advance = self._next_clock(day)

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
                day=day,
                change_seq=new_seq,
                criticality=new_crit,
                windows=new_windows,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            dep.criticality = new_crit
            dep.windows = new_windows
            settings_entry = SettingsHistoryEntry(
                deployment_id=deployment_id,
                day=day,
                seq=new_seq,
                criticality=new_crit,
                windows=list(new_windows),
            )
            self._settings_days[deployment_id].append(day)
            self._settings_history[deployment_id].append(settings_entry)

            self._commit_clock(new_seq, new_highest, day_advance)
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
            new_seq, new_highest, day_advance = self._next_clock(day)
            resp_body = _json_str({"freeze": frz.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/freezes",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_freeze(
                freeze=frz,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._freezes.append(frz)
            dep.freezes.append((frz.from_day, frz.until_day))
            self._commit_clock(new_seq, new_highest, day_advance)
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def post_acceptance(
        self,
        auth_header: str | None,
        idem_headers: list[str],
        raw_body: bytes,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            idem_key = validate_idempotency_key(idem_headers)
            body, canon = validate_acceptance_body(raw_body)

            replay = self._check_idempotency_or_prepare(caller, idem_key, "/acceptances", canon)
            if replay is not None:
                return replay

            day = body["day"]
            if day < self._highest_accepted_day:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/acceptances",
                    canon,
                    ApiError(
                        409,
                        "stale_time",
                        f"day {day} < highest accepted day {self._highest_accepted_day}",
                    ),
                )

            dep_id = body["deployment_id"]
            adv_id = body["advisory_id"]
            dep = self._deployments.get(dep_id)
            if dep is None or (caller.role == "team" and dep.team_id != caller.team_id):
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/acceptances",
                    canon,
                    ApiError(404, "not_found", f"Unknown deployment {dep_id!r}"),
                )

            if (dep_id, adv_id) not in self._exposures:
                return self._record_refusal(
                    caller,
                    idem_key,
                    "/acceptances",
                    canon,
                    ApiError(
                        409,
                        "not_exposed",
                        f"Deployment {dep_id!r} has no open exposure to {adv_id!r}",
                    ),
                )

            new_seq, new_highest, day_advance = self._next_clock(day)
            acc = AcceptanceRecord(
                deployment_id=dep_id,
                advisory_id=adv_id,
                from_day=day,
                until_day=body["until"],
                seq=new_seq,
            )
            resp_body = _json_str({"acceptance": acc.to_dict()})
            rec = IdempotencyRecord(
                caller_id=caller.caller_id,
                key=idem_key,
                path="/acceptances",
                canonical_body=canon,
                status=201,
                response_body=resp_body,
            )
            self._storage.persist_acceptance(
                acceptance=acc,
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._acceptances.append(acc)
            self._acceptances_by_pair[(dep_id, adv_id)].append(acc)
            self._accepted_deps.add(dep_id)
            self._commit_clock(new_seq, new_highest, day_advance)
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
            open_exposures_copy = []
            for exp in self._exposures.values():
                adv = self._advisories[exp.advisory_id]
                fix_by = exp.opened_day + fix_by_delta(adv.severity)
                acc_until = self._accepted_until(exp.deployment_id, exp.advisory_id, day)
                open_exposures_copy.append(
                    {
                        "deployment_id": exp.deployment_id,
                        "advisory_id": exp.advisory_id,
                        "ecosystem": exp.ecosystem,
                        "package": exp.package,
                        "version": exp.version,
                        "opened_day": exp.opened_day,
                        "fix_by": fix_by,
                        "exploited": adv.exploited_day is not None,
                        "overdue": (day > fix_by) and (acc_until is None),
                        "via": list(
                            self._via_by_dep[exp.deployment_id].get(
                                (exp.ecosystem, exp.package), ()
                            )
                        ),
                        "accepted_until": acc_until,
                    }
                )
            release_requires_copy: dict[tuple[str, str, str], list[dict[str, Any]]] = {
                (rel.ecosystem, rel.package, rel.version): [
                    {
                        "package": r["package"],
                        "range": {
                            "introduced": r["range"]["introduced"],
                            "fixed": r["range"]["fixed"],
                        },
                    }
                    for r in rel.requires
                ]
                for rel in self._releases
            }
            history = {
                "past_plan_slots": sorted(
                    (p_day, p.slots) for p_day, p in self._plans.items()
                ),
                "past_plans": [
                    p.to_dict() for _, p in sorted(self._plans.items())
                ],
                "yanked_releases": {
                    key: list(vers) for key, vers in self._yanked_by_pkg.items()
                },
                "release_requires": release_requires_copy,
                "acceptances": {
                    pair: [(a.from_day, a.until_day) for a in accs]
                    for pair, accs in self._acceptances_by_pair.items()
                },
                "dep_scan_days": {
                    did: [s.day for s in scans]
                    for did, scans in self._scan_history.items()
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
            new_seq, new_highest, day_advance = self._next_clock(day)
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
                seq=new_seq,
                highest_day=new_highest,
                day_advance=day_advance,
                rec=rec,
            )

            self._plans[day] = plan_record
            self._commit_clock(new_seq, new_highest, day_advance)
            self._idempotency[(caller.caller_id, idem_key)] = rec
            return 201, resp_body

    def _first_broken_requirement(
        self,
        dep_id: str,
        dep_upgrades: list[tuple[tuple[str, str], str]],
    ) -> tuple[tuple[str, str], str, tuple[str, str], RangeTuple, str | None] | None:
        running = dict(self._deployments[dep_id].packages)
        moved: set[tuple[str, str]] = set()
        for pkg_key, ver in dep_upgrades:
            running[pkg_key] = ver
            moved.add(pkg_key)
        for (eco, pkg), ver in running.items():
            vkey = parse_version(eco, ver)
            for req_pkg, wanted_range in self._get_requires_for_key(eco, pkg, vkey):
                req_key = (eco, req_pkg)
                if (eco, pkg) in moved or req_key in moved:
                    req_ver = running.get(req_key)
                    if req_ver is None or not version_in_range(
                        parse_version(eco, req_ver), wanted_range
                    ):
                        return ((eco, pkg), ver, req_key, wanted_range, req_ver)
        return None

    def _can_close_exposure(
        self,
        dep_id: str,
        target_key: tuple[str, str],
        closing_targets: list[str],
        existing_dep_upgrades: list[tuple[tuple[str, str], str]],
        seen_triples: set[tuple[str, str, str]],
        base_plain_count: int,
        base_shared_keys: set[tuple[str, str, VersionKey]],
        slots: int,
    ) -> bool:
        running = self._deployments[dep_id].packages
        seen_states: set[frozenset[tuple[tuple[str, str], str]]] = set()

        def extra_fits_slots(chosen: dict[tuple[str, str], str]) -> bool:
            plain_added = 0
            shared_added: set[tuple[str, str, VersionKey]] = set()
            for (eco, pkg), ver in chosen.items():
                if eco == "plain":
                    plain_added += 1
                else:
                    sk = (eco, pkg, parse_version(eco, ver))
                    if sk not in base_shared_keys:
                        shared_added.add(sk)
            return (
                base_plain_count + len(base_shared_keys) + plain_added + len(shared_added)
            ) <= slots

        def newer_non_yanked(pkg_key: tuple[str, str]) -> list[str]:
            eco, pkg = pkg_key
            if (dep_id, eco, pkg) in seen_triples:
                return []
            cur_v = running.get(pkg_key)
            if cur_v is None:
                return []
            cur_t = parse_version(eco, cur_v)
            return [
                v
                for v in self._releases_by_pkg.get(pkg_key, ())
                if parse_version(eco, v) > cur_t
                and (eco, pkg, parse_version(eco, v)) not in self._yanked_keys
            ]

        def search(chosen: dict[tuple[str, str], str]) -> bool:
            state_key = frozenset(chosen.items())
            if state_key in seen_states:
                return False
            seen_states.add(state_key)
            if not extra_fits_slots(chosen):
                return False
            problem = self._first_broken_requirement(
                dep_id, existing_dep_upgrades + list(chosen.items())
            )
            if problem is None:
                return True
            holder_key, _, req_key, wanted_range, _ = problem
            options: list[tuple[tuple[str, str], str]] = []
            if req_key not in chosen:
                for v in newer_non_yanked(req_key):
                    if version_in_range(parse_version(req_key[0], v), wanted_range):
                        options.append((req_key, v))
            if holder_key not in chosen:
                for v in newer_non_yanked(holder_key):
                    options.append((holder_key, v))
            for pkg_key, v in options:
                if search({**chosen, pkg_key: v}):
                    return True
            return False

        for v in closing_targets:
            if search({target_key: v}):
                return True
        return False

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
        upgrades_by_dep: dict[str, list[tuple[tuple[str, str], str]]] = defaultdict(list)
        base_plain_count = 0
        base_shared_keys: set[tuple[str, str, VersionKey]] = set()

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
            if eco == "plain":
                base_plain_count += 1
            else:
                base_shared_keys.add((eco, pkg, target_vkey))
            upgrades_by_dep[dep_id].append(((eco, pkg), target_ver))
            normalized.append(
                {
                    "deployment_id": dep_id,
                    "ecosystem": eco,
                    "package": pkg,
                    "version": target_ver,
                }
            )

        cost = base_plain_count + len(base_shared_keys)
        if cost > slots:
            raise RuntimeError(f"Planner slot cost {cost} > slots={slots}")

        for dep_id, dep_upgs in upgrades_by_dep.items():
            problem = self._first_broken_requirement(dep_id, dep_upgs)
            if problem is not None:
                holder_k, holder_v, req_k, wanted_r, running_req = problem
                raise RuntimeError(
                    f"Rule 3 violation on {dep_id}: {holder_k}@{holder_v} requires {req_k} in {wanted_r}, running {running_req}"
                )

        if cost < slots:
            for exp in self._exposures.values():
                if self._accepted_until(exp.deployment_id, exp.advisory_id, day) is not None:
                    continue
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
                closing_targets: list[str] = []
                for rel_ver in self._releases_by_pkg.get((exp.ecosystem, exp.package), ()):
                    rel_t = parse_version(exp.ecosystem, rel_ver)
                    if rel_t <= cur_t:
                        continue
                    if (exp.ecosystem, exp.package, rel_t) in self._yanked_keys:
                        continue
                    if not version_in_ranges(rel_t, adv.range_tuples):
                        closing_targets.append(rel_ver)
                if closing_targets and self._can_close_exposure(
                    exp.deployment_id,
                    (exp.ecosystem, exp.package),
                    closing_targets,
                    upgrades_by_dep.get(exp.deployment_id, []),
                    seen_triples,
                    base_plain_count,
                    base_shared_keys,
                    slots,
                ):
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

    def get_deployment(
        self,
        deployment_id: str,
        auth_header: str | None,
        query_params: dict[str, list[str]] | None = None,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            dep = self._deployments.get(deployment_id)
            if dep is None:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")
            if caller.role == "team" and dep.team_id != caller.team_id:
                raise ApiError(404, "not_found", f"Unknown deployment {deployment_id!r}")
            as_of = validate_as_of_only_query(
                query_params or {}, self._min_as_of_day, self._highest_accepted_day
            )
            if as_of is None:
                return 200, _json_str({"deployment": dep.to_dict()})

            crit, wins = self._settings_at(deployment_id, as_of)
            scan_entry = self._scan_entry_at(deployment_id, as_of)
            if scan_entry is None:
                packages_dict: dict[tuple[str, str], str] = {}
                last_scan_day: int | None = None
            else:
                packages_dict = scan_entry.packages
                last_scan_day = scan_entry.day

            snapshot = Deployment(
                deployment_id=dep.deployment_id,
                team_id=dep.team_id,
                criticality=crit,
                windows=list(wins),
                packages=packages_dict,
                last_scan_day=last_scan_day,
            )
            return 200, _json_str({"deployment": snapshot.to_dict()})

    def _active_rows_for_dep_at(
        self,
        dep_id: str,
        as_of: int,
        known: int | None,
        cutoff_seq: int | None,
        eco_filter: str | None,
        after_adv: str | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if self._import_base_day is not None and as_of < self._import_base_day:
            via_map: dict[tuple[str, str], list[str]] | None = None
            for sp in self._imported_pre_spans_by_dep.get(dep_id, ()):
                if not (
                    sp.valid_from_day <= as_of
                    and (sp.valid_until_day is None or as_of < sp.valid_until_day)
                ):
                    continue
                if eco_filter is not None and sp.ecosystem != eco_filter:
                    continue
                if after_adv is not None and sp.advisory_id <= after_adv:
                    continue
                if via_map is None:
                    via_map = self._via_at(dep_id, as_of, cutoff_seq=cutoff_seq)
                adv = self._advisories[sp.advisory_id]
                fix_by = sp.opened_day + fix_by_delta(adv.severity_on(as_of, cutoff_seq))
                acc_until = self._accepted_until(dep_id, sp.advisory_id, as_of, cutoff_seq)
                rows.append(
                    {
                        "deployment_id": dep_id,
                        "advisory_id": sp.advisory_id,
                        "ecosystem": sp.ecosystem,
                        "package": sp.package,
                        "version": sp.version,
                        "via": list(via_map.get((sp.ecosystem, sp.package), ())),
                        "opened_day": sp.opened_day,
                        "fix_by": fix_by,
                        "exploited": self._is_exploited_on(adv, as_of, cutoff_seq),
                        "overdue": (as_of > fix_by) and (acc_until is None),
                        "accepted_until": acc_until,
                    }
                )
            rows.sort(key=lambda r: r["advisory_id"])
            return rows

        episodes = self._episodes_for_dep(dep_id, known, cutoff_seq)
        for ep in episodes:
            if not (ep.opened_day <= as_of and (ep.closed_day is None or ep.closed_day > as_of)):
                continue
            if eco_filter is not None and ep.ecosystem != eco_filter:
                continue
            if after_adv is not None and ep.advisory_id <= after_adv:
                continue
            ver = ep.changes[0][1]
            via_list = ep.changes[0][2]
            for c_day, c_ver, c_via in ep.changes:
                if c_day <= as_of:
                    ver = c_ver
                    via_list = c_via
                else:
                    break
            adv = self._advisories[ep.advisory_id]
            fix_by = ep.opened_day + fix_by_delta(adv.severity_on(as_of, cutoff_seq))
            acc_until = self._accepted_until(dep_id, ep.advisory_id, as_of, cutoff_seq)
            rows.append(
                {
                    "deployment_id": dep_id,
                    "advisory_id": ep.advisory_id,
                    "ecosystem": ep.ecosystem,
                    "package": ep.package,
                    "version": ver,
                    "via": list(via_list),
                    "opened_day": ep.opened_day,
                    "fix_by": fix_by,
                    "exploited": self._is_exploited_on(adv, as_of, cutoff_seq),
                    "overdue": (as_of > fix_by) and (acc_until is None),
                    "accepted_until": acc_until,
                }
            )
        rows.sort(key=lambda r: r["advisory_id"])
        return rows

    def get_exposures(
        self,
        auth_header: str | None,
        query_params: dict[str, list[str]],
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("team", "ops"))
            dep_filter, eco_filter, limit, after_tuple, as_of, known = validate_exposures_query(
                query_params,
                self._min_as_of_day,
                self._min_known_day,
                self._highest_accepted_day,
            )

            if dep_filter is not None:
                dep = self._deployments.get(dep_filter)
                if dep is None or (caller.role == "team" and dep.team_id != caller.team_id):
                    raise ApiError(404, "not_found", f"Unknown deployment {dep_filter!r}")

            if as_of is None:
                if dep_filter is not None:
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
                items = []
                for k in page_keys:
                    exp = self._exposures[k]
                    adv = self._advisories[k[1]]
                    fix_by = exp.opened_day + fix_by_delta(adv.severity)
                    acc_until = self._accepted_until(k[0], k[1], highest_day)
                    items.append(
                        {
                            "deployment_id": exp.deployment_id,
                            "advisory_id": exp.advisory_id,
                            "ecosystem": exp.ecosystem,
                            "package": exp.package,
                            "version": exp.version,
                            "via": list(
                                self._via_by_dep[k[0]].get((exp.ecosystem, exp.package), ())
                            ),
                            "opened_day": exp.opened_day,
                            "fix_by": fix_by,
                            "exploited": adv.exploited_day is not None,
                            "overdue": (highest_day > fix_by) and (acc_until is None),
                            "accepted_until": acc_until,
                        }
                    )
                return 200, _json_str({"exposures": items, "has_more": has_more})

            # Bitemporal `as_of` / `known` read path
            cutoff_seq = self._cutoff_seq(known)
            items = []
            has_more = False

            if dep_filter is not None:
                after_adv = (
                    after_tuple[1]
                    if (after_tuple is not None and dep_filter == after_tuple[0])
                    else None
                )
                if after_tuple is not None and dep_filter < after_tuple[0]:
                    dep_rows = []
                else:
                    dep_rows = self._active_rows_for_dep_at(
                        dep_filter, as_of, known, cutoff_seq, eco_filter, after_adv
                    )
                has_more = len(dep_rows) > limit
                items = dep_rows[:limit]
            else:
                dep_ids = self._sorted_dep_ids
                start_dep_idx = 0
                if after_tuple is not None:
                    start_dep_idx = bisect.bisect_left(dep_ids, after_tuple[0])
                is_team = caller.role == "team"
                team_id = caller.team_id
                for idx in range(start_dep_idx, len(dep_ids)):
                    did = dep_ids[idx]
                    if is_team and self._deployments[did].team_id != team_id:
                        continue
                    after_adv = (
                        after_tuple[1]
                        if (after_tuple is not None and did == after_tuple[0])
                        else None
                    )
                    dep_rows = self._active_rows_for_dep_at(
                        did, as_of, known, cutoff_seq, eco_filter, after_adv
                    )
                    if not dep_rows:
                        continue
                    remaining = limit + 1 - len(items)
                    if len(dep_rows) >= remaining:
                        items.extend(dep_rows[:remaining])
                        if len(items) > limit:
                            has_more = True
                            items = items[:limit]
                            break
                    else:
                        items.extend(dep_rows)

            return 200, _json_str({"exposures": items, "has_more": has_more})

    def get_summary(
        self,
        auth_header: str | None,
        query_params: dict[str, list[str]] | None = None,
    ) -> tuple[int, str]:
        with self._lock:
            caller = self._authenticate(auth_header)
            self._authorize(caller, ("ops",))
            as_of, known = validate_summary_query(
                query_params or {},
                self._min_as_of_day,
                self._min_known_day,
                self._highest_accepted_day,
            )
            if as_of is None:
                d = self._highest_accepted_day
                open_count = len(self._exposures)
                overdue_count = 0
                exploited_open = 0
                total_risk = 0
                for exp in self._exposures.values():
                    adv = self._advisories[exp.advisory_id]
                    dep = self._deployments[exp.deployment_id]
                    fix_by = exp.opened_day + fix_by_delta(adv.severity)
                    acc_until = self._accepted_until(exp.deployment_id, exp.advisory_id, d)
                    is_exp = adv.exploited_day is not None
                    is_over = (d > fix_by) and (acc_until is None)
                    if is_over:
                        overdue_count += 1
                    if is_exp:
                        exploited_open += 1
                    if acc_until is None:
                        total_risk += exposure_weight(
                            criticality=dep.criticality,
                            severity=adv.severity,
                            exploited_day=adv.exploited_day,
                            fix_by=fix_by,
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

            cutoff_seq = self._cutoff_seq(known)
            cache_key = (as_of, cutoff_seq)
            cached = self._summary_cache.get(cache_key)
            if cached is not None:
                return 200, _json_str(cached)

            open_count = 0
            overdue_count = 0
            exploited_open = 0
            total_risk = 0
            use_pre_spans = (
                self._import_base_day is not None and as_of < self._import_base_day
            )

            # Precompute per-advisory (severity, fix_by_delta, is_exploited) once per query
            adv_cache: dict[str, tuple[int, int, bool]] = {}
            for aid, adv in self._advisories.items():
                sev = adv.severity_on(as_of, cutoff_seq)
                adv_cache[aid] = (
                    sev,
                    fix_by_delta(sev),
                    self._is_exploited_on(adv, as_of, cutoff_seq),
                )
            accepted_deps = self._accepted_deps

            for dep_id in self._sorted_dep_ids:
                crit, _ = self._settings_at(dep_id, as_of, cutoff_seq)
                has_acc = dep_id in accepted_deps
                if use_pre_spans:
                    for sp in self._imported_pre_spans_by_dep.get(dep_id, ()):
                        if not (
                            sp.valid_from_day <= as_of
                            and (sp.valid_until_day is None or as_of < sp.valid_until_day)
                        ):
                            continue
                        sev, delta, is_exp = adv_cache[sp.advisory_id]
                        fix_by = sp.opened_day + delta
                        acc_until = (
                            self._accepted_until(dep_id, sp.advisory_id, as_of, cutoff_seq)
                            if has_acc
                            else None
                        )
                        is_over = (as_of > fix_by) and (acc_until is None)
                        open_count += 1
                        if is_over:
                            overdue_count += 1
                        if is_exp:
                            exploited_open += 1
                        if acc_until is None:
                            total_risk += (
                                crit * sev * (10 if is_exp else 1) * (5 if is_over else 1)
                            )
                else:
                    for ep in self._episodes_for_dep(dep_id, known, cutoff_seq):
                        if not (
                            ep.opened_day <= as_of
                            and (ep.closed_day is None or ep.closed_day > as_of)
                        ):
                            continue
                        sev, delta, is_exp = adv_cache[ep.advisory_id]
                        fix_by = ep.opened_day + delta
                        acc_until = (
                            self._accepted_until(dep_id, ep.advisory_id, as_of, cutoff_seq)
                            if has_acc
                            else None
                        )
                        is_over = (as_of > fix_by) and (acc_until is None)
                        open_count += 1
                        if is_over:
                            overdue_count += 1
                        if is_exp:
                            exploited_open += 1
                        if acc_until is None:
                            total_risk += (
                                crit * sev * (10 if is_exp else 1) * (5 if is_over else 1)
                            )

            summary_obj = {
                "day": as_of,
                "open_exposures": open_count,
                "overdue": overdue_count,
                "exploited_open": exploited_open,
                "risk": total_risk,
            }
            self._summary_cache[cache_key] = summary_obj
            return 200, _json_str(summary_obj)
