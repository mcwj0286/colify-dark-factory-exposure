"""Durable SQLite persistence layer for Exposure Stage 4."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from app.domain import (
    AcceptanceRecord,
    Advisory,
    AdvisoryRevision,
    Deployment,
    ExposureHistorySpan,
    FreezeRecord,
    IdempotencyRecord,
    ImportedBaseEpisode,
    PlanRecord,
    ReleaseRecord,
    ScanHistoryEntry,
    SettingsHistoryEntry,
    YankRecord,
    parse_range_tuple,
)


def _encode_packages(packages: dict[tuple[str, str], str]) -> str:
    return json.dumps(
        [
            {"ecosystem": eco, "package": pkg, "version": packages[(eco, pkg)]}
            for eco, pkg in sorted(packages)
        ]
    )


def _decode_packages(raw_json: str) -> dict[tuple[str, str], str]:
    items = json.loads(raw_json)
    return {(item["ecosystem"], item["package"]): item["version"] for item in items}


class SQLiteStorage:
    """Crash-safe WAL+FULL SQLite store for all Stage 4 state and idempotency records."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_pragmas_and_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=FULL;")
        cur.execute("PRAGMA foreign_keys=OFF;")
        cur.execute("PRAGMA temp_store=MEMORY;")
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS day_advances (
                day INTEGER PRIMARY KEY,
                prev_seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS teams (
                team_id TEXT PRIMARY KEY,
                token TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS used_tokens (
                token TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS deployments (
                deployment_id TEXT PRIMARY KEY,
                team_id TEXT NOT NULL,
                criticality INTEGER NOT NULL,
                windows_json TEXT NOT NULL,
                packages_json TEXT NOT NULL,
                last_scan_day INTEGER
            );
            CREATE TABLE IF NOT EXISTS releases (
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                day INTEGER NOT NULL,
                requires_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (ecosystem, package, version)
            );
            CREATE TABLE IF NOT EXISTS deployment_settings_history (
                deployment_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                criticality INTEGER NOT NULL,
                windows_json TEXT NOT NULL,
                PRIMARY KEY (deployment_id, day, seq)
            );
            CREATE TABLE IF NOT EXISTS deployment_scan_history (
                deployment_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                packages_json TEXT NOT NULL,
                PRIMARY KEY (deployment_id, day, seq)
            );
            CREATE TABLE IF NOT EXISTS imported_base_deployments (
                deployment_id TEXT PRIMARY KEY,
                packages_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS imported_base_episodes (
                deployment_id TEXT NOT NULL,
                advisory_id TEXT NOT NULL,
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                opened_day INTEGER NOT NULL,
                PRIMARY KEY (deployment_id, advisory_id)
            );
            CREATE TABLE IF NOT EXISTS imported_pre_spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT NOT NULL,
                advisory_id TEXT NOT NULL,
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                opened_day INTEGER NOT NULL,
                fix_by INTEGER NOT NULL,
                valid_from_day INTEGER NOT NULL,
                valid_until_day INTEGER
            );
            CREATE TABLE IF NOT EXISTS yanks (
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                day INTEGER NOT NULL,
                PRIMARY KEY (ecosystem, package, version)
            );
            CREATE TABLE IF NOT EXISTS freezes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT NOT NULL,
                from_day INTEGER NOT NULL,
                until_day INTEGER NOT NULL,
                day INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS advisories (
                advisory_id TEXT PRIMARY KEY,
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                ranges_json TEXT NOT NULL,
                severity INTEGER NOT NULL,
                likelihood INTEGER NOT NULL,
                published_day INTEGER NOT NULL,
                exploited_day INTEGER,
                published_seq INTEGER NOT NULL,
                exploited_seq INTEGER,
                amended_day INTEGER,
                withdrawn_day INTEGER,
                withdrawn_seq INTEGER
            );
            CREATE TABLE IF NOT EXISTS advisory_revisions (
                advisory_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                day INTEGER NOT NULL,
                ranges_json TEXT NOT NULL,
                severity INTEGER NOT NULL,
                PRIMARY KEY (advisory_id, seq)
            );
            CREATE TABLE IF NOT EXISTS acceptances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT NOT NULL,
                advisory_id TEXT NOT NULL,
                from_day INTEGER NOT NULL,
                until_day INTEGER NOT NULL,
                seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS plans (
                day INTEGER PRIMARY KEY,
                slots INTEGER NOT NULL,
                upgrades_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS idempotency (
                caller_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                path TEXT NOT NULL,
                canonical_body TEXT NOT NULL,
                status INTEGER NOT NULL,
                response_body TEXT NOT NULL,
                PRIMARY KEY (caller_id, idempotency_key)
            );
            """
        )

    def _begin(self) -> sqlite3.Cursor:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        return cur

    def _insert_idempotency(self, cur: sqlite3.Cursor, rec: IdempotencyRecord) -> None:
        cur.execute(
            """
            INSERT INTO idempotency (
                caller_id, idempotency_key, path, canonical_body, status, response_body
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rec.caller_id,
                rec.key,
                rec.path,
                rec.canonical_body,
                rec.status,
                rec.response_body,
            ),
        )

    def _update_clock(
        self,
        cur: sqlite3.Cursor,
        *,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
    ) -> None:
        cur.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('seq', ?)",
            (str(seq),),
        )
        cur.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
            (str(highest_day),),
        )
        if day_advance is not None:
            cur.execute(
                "INSERT INTO day_advances (day, prev_seq) VALUES (?, ?)",
                day_advance,
            )

    def load_all(self) -> dict[str, Any]:
        """Load complete persisted state from SQLite on startup."""
        cur = self._conn.cursor()
        meta = {row["key"]: row["value"] for row in cur.execute("SELECT key, value FROM meta")}
        highest_day = int(meta.get("highest_accepted_day", "0"))
        min_as_of_day = int(meta.get("min_as_of_day", "0"))
        min_scan_day = int(meta.get("min_scan_day", "0"))
        min_known_day = int(meta.get("min_known_day", "0"))
        seq = int(meta.get("seq", "0"))
        import_base_day_raw = meta.get("import_base_day")
        import_base_day = int(import_base_day_raw) if import_base_day_raw is not None else None
        role_tokens = {
            "feed": meta.get("feed_token"),
            "scanner": meta.get("scanner_token"),
            "ops": meta.get("ops_token"),
        }

        day_advances: list[tuple[int, int]] = [
            (row["day"], row["prev_seq"])
            for row in cur.execute("SELECT day, prev_seq FROM day_advances ORDER BY day ASC")
        ]

        teams: dict[str, str] = {
            row["team_id"]: row["token"]
            for row in cur.execute("SELECT team_id, token FROM teams")
        }

        used_tokens: set[str] = {
            row["token"] for row in cur.execute("SELECT token FROM used_tokens")
        }

        freezes: list[FreezeRecord] = [
            FreezeRecord(
                deployment_id=row["deployment_id"],
                from_day=row["from_day"],
                until_day=row["until_day"],
                day=row["day"],
            )
            for row in cur.execute(
                "SELECT deployment_id, from_day, until_day, day FROM freezes ORDER BY id ASC"
            )
        ]
        freezes_by_dep: dict[str, list[tuple[int, int]]] = {}
        for frz in freezes:
            freezes_by_dep.setdefault(frz.deployment_id, []).append(
                (frz.from_day, frz.until_day)
            )

        deployments: dict[str, Deployment] = {}
        for row in cur.execute(
            "SELECT deployment_id, team_id, criticality, windows_json, packages_json, last_scan_day FROM deployments"
        ):
            did = row["deployment_id"]
            deployments[did] = Deployment(
                deployment_id=did,
                team_id=row["team_id"],
                criticality=row["criticality"],
                windows=json.loads(row["windows_json"]),
                packages=_decode_packages(row["packages_json"]),
                last_scan_day=row["last_scan_day"],
                freezes=list(freezes_by_dep.get(did, ())),
            )

        releases: list[ReleaseRecord] = [
            ReleaseRecord(
                ecosystem=row["ecosystem"],
                package=row["package"],
                version=row["version"],
                day=row["day"],
                requires=json.loads(row["requires_json"]),
            )
            for row in cur.execute(
                "SELECT ecosystem, package, version, day, requires_json FROM releases"
            )
        ]

        settings_history: list[SettingsHistoryEntry] = [
            SettingsHistoryEntry(
                deployment_id=row["deployment_id"],
                day=row["day"],
                seq=row["seq"],
                criticality=row["criticality"],
                windows=json.loads(row["windows_json"]),
            )
            for row in cur.execute(
                "SELECT deployment_id, day, seq, criticality, windows_json FROM deployment_settings_history ORDER BY deployment_id ASC, day ASC, seq ASC"
            )
        ]

        scan_history: list[ScanHistoryEntry] = [
            ScanHistoryEntry(
                deployment_id=row["deployment_id"],
                day=row["day"],
                seq=row["seq"],
                packages=_decode_packages(row["packages_json"]),
            )
            for row in cur.execute(
                "SELECT deployment_id, day, seq, packages_json FROM deployment_scan_history ORDER BY deployment_id ASC, day ASC, seq ASC"
            )
        ]

        imported_base_deployments: dict[str, dict[tuple[str, str], str]] = {
            row["deployment_id"]: _decode_packages(row["packages_json"])
            for row in cur.execute(
                "SELECT deployment_id, packages_json FROM imported_base_deployments"
            )
        }

        imported_base_episodes: list[ImportedBaseEpisode] = [
            ImportedBaseEpisode(
                deployment_id=row["deployment_id"],
                advisory_id=row["advisory_id"],
                ecosystem=row["ecosystem"],
                package=row["package"],
                version=row["version"],
                opened_day=row["opened_day"],
            )
            for row in cur.execute(
                "SELECT deployment_id, advisory_id, ecosystem, package, version, opened_day FROM imported_base_episodes"
            )
        ]

        imported_pre_spans: list[ExposureHistorySpan] = [
            ExposureHistorySpan(
                span_id=row["id"],
                deployment_id=row["deployment_id"],
                advisory_id=row["advisory_id"],
                ecosystem=row["ecosystem"],
                package=row["package"],
                version=row["version"],
                opened_day=row["opened_day"],
                fix_by=row["fix_by"],
                valid_from_day=row["valid_from_day"],
                valid_until_day=row["valid_until_day"],
            )
            for row in cur.execute(
                """
                SELECT id, deployment_id, advisory_id, ecosystem, package, version,
                       opened_day, fix_by, valid_from_day, valid_until_day
                FROM imported_pre_spans
                ORDER BY id ASC
                """
            )
        ]

        yanks: list[YankRecord] = [
            YankRecord(
                ecosystem=row["ecosystem"],
                package=row["package"],
                version=row["version"],
                day=row["day"],
            )
            for row in cur.execute("SELECT ecosystem, package, version, day FROM yanks")
        ]

        adv_eco_map: dict[str, str] = {}
        advisories: dict[str, Advisory] = {}
        for row in cur.execute(
            """
            SELECT advisory_id, ecosystem, package, ranges_json, severity, likelihood,
                   published_day, exploited_day, published_seq, exploited_seq,
                   amended_day, withdrawn_day, withdrawn_seq
            FROM advisories
            """
        ):
            eco = row["ecosystem"]
            aid = row["advisory_id"]
            adv_eco_map[aid] = eco
            ranges = json.loads(row["ranges_json"])
            advisories[aid] = Advisory(
                advisory_id=aid,
                ecosystem=eco,
                package=row["package"],
                ranges=ranges,
                range_tuples=[parse_range_tuple(eco, r) for r in ranges],
                severity=row["severity"],
                likelihood=row["likelihood"],
                published_day=row["published_day"],
                exploited_day=row["exploited_day"],
                published_seq=row["published_seq"],
                exploited_seq=row["exploited_seq"],
                amended_day=row["amended_day"],
                withdrawn_day=row["withdrawn_day"],
                withdrawn_seq=row["withdrawn_seq"],
                revisions=[],
            )

        for row in cur.execute(
            "SELECT advisory_id, seq, day, ranges_json, severity FROM advisory_revisions ORDER BY advisory_id ASC, day ASC, seq ASC"
        ):
            aid = row["advisory_id"]
            eco = adv_eco_map[aid]
            ranges = json.loads(row["ranges_json"])
            advisories[aid].revisions.append(
                AdvisoryRevision(
                    advisory_id=aid,
                    day=row["day"],
                    seq=row["seq"],
                    ranges=ranges,
                    range_tuples=[parse_range_tuple(eco, r) for r in ranges],
                    severity=row["severity"],
                )
            )

        acceptances: list[AcceptanceRecord] = [
            AcceptanceRecord(
                deployment_id=row["deployment_id"],
                advisory_id=row["advisory_id"],
                from_day=row["from_day"],
                until_day=row["until_day"],
                seq=row["seq"],
            )
            for row in cur.execute(
                "SELECT deployment_id, advisory_id, from_day, until_day, seq FROM acceptances ORDER BY id ASC"
            )
        ]

        plans: dict[int, PlanRecord] = {}
        for row in cur.execute("SELECT day, slots, upgrades_json FROM plans"):
            plans[row["day"]] = PlanRecord(
                day=row["day"],
                slots=row["slots"],
                upgrades=json.loads(row["upgrades_json"]),
            )

        idempotency: dict[tuple[str, str], IdempotencyRecord] = {}
        for row in cur.execute(
            "SELECT caller_id, idempotency_key, path, canonical_body, status, response_body FROM idempotency"
        ):
            idempotency[(row["caller_id"], row["idempotency_key"])] = IdempotencyRecord(
                caller_id=row["caller_id"],
                key=row["idempotency_key"],
                path=row["path"],
                canonical_body=row["canonical_body"],
                status=row["status"],
                response_body=row["response_body"],
            )

        return {
            "highest_accepted_day": highest_day,
            "min_as_of_day": min_as_of_day,
            "min_scan_day": min_scan_day,
            "min_known_day": min_known_day,
            "seq": seq,
            "import_base_day": import_base_day,
            "day_advances": day_advances,
            "role_tokens": role_tokens,
            "teams": teams,
            "used_tokens": used_tokens,
            "deployments": deployments,
            "releases": releases,
            "yanks": yanks,
            "freezes": freezes,
            "advisories": advisories,
            "acceptances": acceptances,
            "plans": plans,
            "idempotency": idempotency,
            "settings_history": settings_history,
            "scan_history": scan_history,
            "imported_base_deployments": imported_base_deployments,
            "imported_base_episodes": imported_base_episodes,
            "imported_pre_spans": imported_pre_spans,
        }

    def replace_all(
        self,
        *,
        highest_accepted_day: int,
        min_as_of_day: int,
        min_scan_day: int,
        min_known_day: int,
        seq: int,
        import_base_day: int | None,
        day_advances: list[tuple[int, int]],
        role_tokens: dict[str, str | None],
        teams: dict[str, str],
        used_tokens: set[str],
        deployments: dict[str, Deployment],
        releases: list[ReleaseRecord],
        yanks: list[YankRecord],
        freezes: list[FreezeRecord],
        advisories: dict[str, Advisory],
        acceptances: list[AcceptanceRecord],
        plans: dict[int, PlanRecord],
        idempotency: dict[tuple[str, str], IdempotencyRecord],
        settings_history: list[SettingsHistoryEntry],
        scan_history: list[ScanHistoryEntry],
        imported_base_deployments: dict[str, dict[tuple[str, str], str]],
        imported_base_episodes: list[ImportedBaseEpisode],
        imported_pre_spans: list[ExposureHistorySpan],
    ) -> None:
        """Atomically replace entire database contents (reset or import)."""
        cur = self._begin()
        try:
            for tbl in (
                "meta",
                "day_advances",
                "teams",
                "used_tokens",
                "deployments",
                "releases",
                "yanks",
                "freezes",
                "advisories",
                "advisory_revisions",
                "acceptances",
                "plans",
                "idempotency",
                "deployment_settings_history",
                "deployment_scan_history",
                "imported_base_deployments",
                "imported_base_episodes",
                "imported_pre_spans",
            ):
                cur.execute(f"DELETE FROM {tbl};")

            meta_rows = [
                ("highest_accepted_day", str(highest_accepted_day)),
                ("min_as_of_day", str(min_as_of_day)),
                ("min_scan_day", str(min_scan_day)),
                ("min_known_day", str(min_known_day)),
                ("seq", str(seq)),
            ]
            if import_base_day is not None:
                meta_rows.append(("import_base_day", str(import_base_day)))
            for role in ("feed", "scanner", "ops"):
                tok = role_tokens.get(role)
                if tok is not None:
                    meta_rows.append((f"{role}_token", tok))
            cur.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)

            if day_advances:
                cur.executemany(
                    "INSERT INTO day_advances (day, prev_seq) VALUES (?, ?)",
                    day_advances,
                )
            if teams:
                cur.executemany(
                    "INSERT INTO teams (team_id, token) VALUES (?, ?)",
                    list(teams.items()),
                )
            if used_tokens:
                cur.executemany(
                    "INSERT INTO used_tokens (token) VALUES (?)",
                    [(t,) for t in used_tokens],
                )
            if deployments:
                cur.executemany(
                    """
                    INSERT INTO deployments (
                        deployment_id, team_id, criticality, windows_json, packages_json, last_scan_day
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            d.deployment_id,
                            d.team_id,
                            d.criticality,
                            json.dumps(d.windows),
                            _encode_packages(d.packages),
                            d.last_scan_day,
                        )
                        for d in deployments.values()
                    ],
                )
            if releases:
                cur.executemany(
                    "INSERT INTO releases (ecosystem, package, version, day, requires_json) VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            r.ecosystem,
                            r.package,
                            r.version,
                            r.day,
                            json.dumps(r.requires),
                        )
                        for r in releases
                    ],
                )
            if yanks:
                cur.executemany(
                    "INSERT INTO yanks (ecosystem, package, version, day) VALUES (?, ?, ?, ?)",
                    [(y.ecosystem, y.package, y.version, y.day) for y in yanks],
                )
            if freezes:
                cur.executemany(
                    "INSERT INTO freezes (deployment_id, from_day, until_day, day) VALUES (?, ?, ?, ?)",
                    [(f.deployment_id, f.from_day, f.until_day, f.day) for f in freezes],
                )
            if advisories:
                cur.executemany(
                    """
                    INSERT INTO advisories (
                        advisory_id, ecosystem, package, ranges_json, severity, likelihood,
                        published_day, exploited_day, published_seq, exploited_seq,
                        amended_day, withdrawn_day, withdrawn_seq
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            a.advisory_id,
                            a.ecosystem,
                            a.package,
                            json.dumps(a.ranges),
                            a.severity,
                            a.likelihood,
                            a.published_day,
                            a.exploited_day,
                            a.published_seq,
                            a.exploited_seq,
                            a.amended_day,
                            a.withdrawn_day,
                            a.withdrawn_seq,
                        )
                        for a in advisories.values()
                    ],
                )
                rev_rows = [
                    (rev.advisory_id, rev.seq, rev.day, json.dumps(rev.ranges), rev.severity)
                    for a in advisories.values()
                    for rev in a.revisions
                ]
                if rev_rows:
                    cur.executemany(
                        """
                        INSERT INTO advisory_revisions (
                            advisory_id, seq, day, ranges_json, severity
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        rev_rows,
                    )
            if acceptances:
                cur.executemany(
                    "INSERT INTO acceptances (deployment_id, advisory_id, from_day, until_day, seq) VALUES (?, ?, ?, ?, ?)",
                    [
                        (a.deployment_id, a.advisory_id, a.from_day, a.until_day, a.seq)
                        for a in acceptances
                    ],
                )
            if plans:
                cur.executemany(
                    "INSERT INTO plans (day, slots, upgrades_json) VALUES (?, ?, ?)",
                    [(p.day, p.slots, json.dumps(p.upgrades)) for p in plans.values()],
                )
            if idempotency:
                cur.executemany(
                    """
                    INSERT INTO idempotency (
                        caller_id, idempotency_key, path, canonical_body, status, response_body
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            r.caller_id,
                            r.key,
                            r.path,
                            r.canonical_body,
                            r.status,
                            r.response_body,
                        )
                        for r in idempotency.values()
                    ],
                )
            if settings_history:
                cur.executemany(
                    """
                    INSERT INTO deployment_settings_history (
                        deployment_id, day, seq, criticality, windows_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (s.deployment_id, s.day, s.seq, s.criticality, json.dumps(s.windows))
                        for s in settings_history
                    ],
                )
            if scan_history:
                cur.executemany(
                    """
                    INSERT INTO deployment_scan_history (
                        deployment_id, day, seq, packages_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (s.deployment_id, s.day, s.seq, _encode_packages(s.packages))
                        for s in scan_history
                    ],
                )
            if imported_base_deployments:
                cur.executemany(
                    "INSERT INTO imported_base_deployments (deployment_id, packages_json) VALUES (?, ?)",
                    [
                        (did, _encode_packages(pkgs))
                        for did, pkgs in imported_base_deployments.items()
                    ],
                )
            if imported_base_episodes:
                cur.executemany(
                    """
                    INSERT INTO imported_base_episodes (
                        deployment_id, advisory_id, ecosystem, package, version, opened_day
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            ep.deployment_id,
                            ep.advisory_id,
                            ep.ecosystem,
                            ep.package,
                            ep.version,
                            ep.opened_day,
                        )
                        for ep in imported_base_episodes
                    ],
                )
            if imported_pre_spans:
                cur.executemany(
                    """
                    INSERT INTO imported_pre_spans (
                        deployment_id, advisory_id, ecosystem, package, version,
                        opened_day, fix_by, valid_from_day, valid_until_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            sp.deployment_id,
                            sp.advisory_id,
                            sp.ecosystem,
                            sp.package,
                            sp.version,
                            sp.opened_day,
                            sp.fix_by,
                            sp.valid_from_day,
                            sp.valid_until_day,
                        )
                        for sp in imported_pre_spans
                    ],
                )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_idempotency_refusal(self, rec: IdempotencyRecord) -> None:
        cur = self._begin()
        try:
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_token_rotation(
        self,
        *,
        role: str | None,
        team_id: str | None,
        new_token: str,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            if role is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    (f"{role}_token", new_token),
                )
            else:
                cur.execute(
                    "UPDATE teams SET token = ? WHERE team_id = ?",
                    (new_token, team_id),
                )
            cur.execute("INSERT OR IGNORE INTO used_tokens (token) VALUES (?)", (new_token,))
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_release(
        self,
        *,
        release: ReleaseRecord,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO releases (ecosystem, package, version, day, requires_json) VALUES (?, ?, ?, ?, ?)",
                (
                    release.ecosystem,
                    release.package,
                    release.version,
                    release.day,
                    json.dumps(release.requires),
                ),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_yank(
        self,
        *,
        yank: YankRecord,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO yanks (ecosystem, package, version, day) VALUES (?, ?, ?, ?)",
                (yank.ecosystem, yank.package, yank.version, yank.day),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_freeze(
        self,
        *,
        freeze: FreezeRecord,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO freezes (deployment_id, from_day, until_day, day) VALUES (?, ?, ?, ?)",
                (freeze.deployment_id, freeze.from_day, freeze.until_day, freeze.day),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_acceptance(
        self,
        *,
        acceptance: AcceptanceRecord,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO acceptances (deployment_id, advisory_id, from_day, until_day, seq) VALUES (?, ?, ?, ?, ?)",
                (
                    acceptance.deployment_id,
                    acceptance.advisory_id,
                    acceptance.from_day,
                    acceptance.until_day,
                    acceptance.seq,
                ),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_advisory(
        self,
        *,
        advisory: Advisory,
        revision: AdvisoryRevision,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            ranges_json = json.dumps(advisory.ranges)
            cur.execute(
                """
                INSERT INTO advisories (
                    advisory_id, ecosystem, package, ranges_json, severity, likelihood,
                    published_day, exploited_day, published_seq, exploited_seq,
                    amended_day, withdrawn_day, withdrawn_seq
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    advisory.advisory_id,
                    advisory.ecosystem,
                    advisory.package,
                    ranges_json,
                    advisory.severity,
                    advisory.likelihood,
                    advisory.published_day,
                    advisory.exploited_day,
                    advisory.published_seq,
                    advisory.exploited_seq,
                    advisory.amended_day,
                    advisory.withdrawn_day,
                    advisory.withdrawn_seq,
                ),
            )
            cur.execute(
                """
                INSERT INTO advisory_revisions (
                    advisory_id, seq, day, ranges_json, severity
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    revision.advisory_id,
                    revision.seq,
                    revision.day,
                    ranges_json,
                    revision.severity,
                ),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_amendment(
        self,
        *,
        advisory_id: str,
        ranges: list[dict[str, str | None]],
        severity: int,
        amended_day: int,
        revision: AdvisoryRevision,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            ranges_json = json.dumps(ranges)
            cur.execute(
                """
                UPDATE advisories
                SET ranges_json = ?, severity = ?, amended_day = ?
                WHERE advisory_id = ?
                """,
                (ranges_json, severity, amended_day, advisory_id),
            )
            cur.execute(
                """
                INSERT INTO advisory_revisions (
                    advisory_id, seq, day, ranges_json, severity
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    revision.advisory_id,
                    revision.seq,
                    revision.day,
                    ranges_json,
                    revision.severity,
                ),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_withdrawal(
        self,
        *,
        advisory_id: str,
        withdrawn_day: int,
        withdrawn_seq: int,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE advisories SET withdrawn_day = ?, withdrawn_seq = ? WHERE advisory_id = ?",
                (withdrawn_day, withdrawn_seq, advisory_id),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_exploited(
        self,
        *,
        advisory_id: str,
        exploited_day: int,
        exploited_seq: int,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE advisories SET exploited_day = ?, exploited_seq = ? WHERE advisory_id = ?",
                (exploited_day, exploited_seq, advisory_id),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_scan(
        self,
        *,
        deployment_id: str,
        scan_day: int,
        scan_seq: int,
        scan_packages: dict[tuple[str, str], str],
        current_packages: dict[tuple[str, str], str],
        last_scan_day: int,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE deployments SET packages_json = ?, last_scan_day = ? WHERE deployment_id = ?",
                (_encode_packages(current_packages), last_scan_day, deployment_id),
            )
            cur.execute(
                "INSERT INTO deployment_scan_history (deployment_id, day, seq, packages_json) VALUES (?, ?, ?, ?)",
                (deployment_id, scan_day, scan_seq, _encode_packages(scan_packages)),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_change(
        self,
        *,
        deployment_id: str,
        day: int,
        change_seq: int,
        criticality: int,
        windows: list[int],
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            windows_json = json.dumps(windows)
            cur.execute(
                "UPDATE deployments SET criticality = ?, windows_json = ? WHERE deployment_id = ?",
                (criticality, windows_json, deployment_id),
            )
            cur.execute(
                """
                INSERT INTO deployment_settings_history (
                    deployment_id, day, seq, criticality, windows_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (deployment_id, day, change_seq, criticality, windows_json),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_plan(
        self,
        *,
        plan: PlanRecord,
        seq: int,
        highest_day: int,
        day_advance: tuple[int, int] | None,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO plans (day, slots, upgrades_json) VALUES (?, ?, ?)",
                (plan.day, plan.slots, json.dumps(plan.upgrades)),
            )
            self._update_clock(cur, seq=seq, highest_day=highest_day, day_advance=day_advance)
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
