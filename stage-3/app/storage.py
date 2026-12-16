"""Durable SQLite persistence layer for Exposure Stage 3."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from app.domain import (
    Advisory,
    Deployment,
    Exposure,
    ExposureHistorySpan,
    FreezeRecord,
    IdempotencyRecord,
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
    """Crash-safe WAL+FULL SQLite store for all Stage 3 state and idempotency records."""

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
                criticality INTEGER NOT NULL,
                windows_json TEXT NOT NULL,
                PRIMARY KEY (deployment_id, day)
            );
            CREATE TABLE IF NOT EXISTS deployment_scan_history (
                deployment_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                packages_json TEXT NOT NULL,
                PRIMARY KEY (deployment_id, day)
            );
            CREATE TABLE IF NOT EXISTS exposure_history (
                id INTEGER PRIMARY KEY,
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
                exploited_day INTEGER
            );
            CREATE TABLE IF NOT EXISTS exposures (
                deployment_id TEXT NOT NULL,
                advisory_id TEXT NOT NULL,
                ecosystem TEXT NOT NULL,
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                opened_day INTEGER NOT NULL,
                fix_by INTEGER NOT NULL,
                PRIMARY KEY (deployment_id, advisory_id)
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

    def load_all(self) -> dict[str, Any]:
        """Load complete persisted state from SQLite on startup."""
        cur = self._conn.cursor()
        meta = {row["key"]: row["value"] for row in cur.execute("SELECT key, value FROM meta")}
        highest_day = int(meta.get("highest_accepted_day", "0"))
        min_as_of_day = int(meta.get("min_as_of_day", "0"))
        role_tokens = {
            "feed": meta.get("feed_token"),
            "scanner": meta.get("scanner_token"),
            "ops": meta.get("ops_token"),
        }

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
                criticality=row["criticality"],
                windows=json.loads(row["windows_json"]),
            )
            for row in cur.execute(
                "SELECT deployment_id, day, criticality, windows_json FROM deployment_settings_history ORDER BY deployment_id ASC, day ASC"
            )
        ]

        scan_history: list[ScanHistoryEntry] = [
            ScanHistoryEntry(
                deployment_id=row["deployment_id"],
                day=row["day"],
                packages=_decode_packages(row["packages_json"]),
            )
            for row in cur.execute(
                "SELECT deployment_id, day, packages_json FROM deployment_scan_history ORDER BY deployment_id ASC, day ASC"
            )
        ]

        exposure_history: list[ExposureHistorySpan] = [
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
                FROM exposure_history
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

        advisories: dict[str, Advisory] = {}
        for row in cur.execute(
            "SELECT advisory_id, ecosystem, package, ranges_json, severity, likelihood, published_day, exploited_day FROM advisories"
        ):
            eco = row["ecosystem"]
            ranges = json.loads(row["ranges_json"])
            advisories[row["advisory_id"]] = Advisory(
                advisory_id=row["advisory_id"],
                ecosystem=eco,
                package=row["package"],
                ranges=ranges,
                range_tuples=[parse_range_tuple(eco, r) for r in ranges],
                severity=row["severity"],
                likelihood=row["likelihood"],
                published_day=row["published_day"],
                exploited_day=row["exploited_day"],
            )

        exposures: dict[tuple[str, str], Exposure] = {}
        for row in cur.execute(
            "SELECT deployment_id, advisory_id, ecosystem, package, version, opened_day, fix_by FROM exposures"
        ):
            exposures[(row["deployment_id"], row["advisory_id"])] = Exposure(
                deployment_id=row["deployment_id"],
                advisory_id=row["advisory_id"],
                ecosystem=row["ecosystem"],
                package=row["package"],
                version=row["version"],
                opened_day=row["opened_day"],
                fix_by=row["fix_by"],
            )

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
            "role_tokens": role_tokens,
            "teams": teams,
            "used_tokens": used_tokens,
            "deployments": deployments,
            "releases": releases,
            "yanks": yanks,
            "freezes": freezes,
            "advisories": advisories,
            "exposures": exposures,
            "plans": plans,
            "idempotency": idempotency,
            "settings_history": settings_history,
            "scan_history": scan_history,
            "exposure_history": exposure_history,
        }

    def replace_all(
        self,
        *,
        highest_accepted_day: int,
        min_as_of_day: int,
        role_tokens: dict[str, str | None],
        teams: dict[str, str],
        used_tokens: set[str],
        deployments: dict[str, Deployment],
        releases: list[ReleaseRecord],
        yanks: list[YankRecord],
        freezes: list[FreezeRecord],
        advisories: dict[str, Advisory],
        exposures: dict[tuple[str, str], Exposure],
        plans: dict[int, PlanRecord],
        idempotency: dict[tuple[str, str], IdempotencyRecord],
        settings_history: list[SettingsHistoryEntry],
        scan_history: list[ScanHistoryEntry],
        exposure_history: list[ExposureHistorySpan],
    ) -> None:
        """Atomically replace entire database contents (reset or import)."""
        cur = self._begin()
        try:
            for tbl in (
                "meta",
                "teams",
                "used_tokens",
                "deployments",
                "releases",
                "yanks",
                "freezes",
                "advisories",
                "exposures",
                "plans",
                "idempotency",
                "deployment_settings_history",
                "deployment_scan_history",
                "exposure_history",
            ):
                cur.execute(f"DELETE FROM {tbl};")

            meta_rows = [
                ("highest_accepted_day", str(highest_accepted_day)),
                ("min_as_of_day", str(min_as_of_day)),
            ]
            for role in ("feed", "scanner", "ops"):
                tok = role_tokens.get(role)
                if tok is not None:
                    meta_rows.append((f"{role}_token", tok))
            cur.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)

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
                        advisory_id, ecosystem, package, ranges_json, severity, likelihood, published_day, exploited_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
                        )
                        for a in advisories.values()
                    ],
                )
            if exposures:
                cur.executemany(
                    """
                    INSERT INTO exposures (
                        deployment_id, advisory_id, ecosystem, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
                            e.ecosystem,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                        )
                        for e in exposures.values()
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
                        deployment_id, day, criticality, windows_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (s.deployment_id, s.day, s.criticality, json.dumps(s.windows))
                        for s in settings_history
                    ],
                )
            if scan_history:
                cur.executemany(
                    """
                    INSERT INTO deployment_scan_history (
                        deployment_id, day, packages_json
                    ) VALUES (?, ?, ?)
                    """,
                    [
                        (s.deployment_id, s.day, _encode_packages(s.packages))
                        for s in scan_history
                    ],
                )
            if exposure_history:
                cur.executemany(
                    """
                    INSERT INTO exposure_history (
                        id, deployment_id, advisory_id, ecosystem, package, version,
                        opened_day, fix_by, valid_from_day, valid_until_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.span_id,
                            e.deployment_id,
                            e.advisory_id,
                            e.ecosystem,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                            e.valid_from_day,
                            e.valid_until_day,
                        )
                        for e in exposure_history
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
        highest_day: int,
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
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_release(
        self,
        *,
        release: ReleaseRecord,
        highest_day: int,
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
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_yank(
        self,
        *,
        yank: YankRecord,
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO yanks (ecosystem, package, version, day) VALUES (?, ?, ?, ?)",
                (yank.ecosystem, yank.package, yank.version, yank.day),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_freeze(
        self,
        *,
        freeze: FreezeRecord,
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO freezes (deployment_id, from_day, until_day, day) VALUES (?, ?, ?, ?)",
                (freeze.deployment_id, freeze.from_day, freeze.until_day, freeze.day),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_advisory(
        self,
        *,
        advisory: Advisory,
        opened_exposures: list[Exposure],
        new_spans: list[ExposureHistorySpan],
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                """
                INSERT INTO advisories (
                    advisory_id, ecosystem, package, ranges_json, severity, likelihood, published_day, exploited_day
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    advisory.advisory_id,
                    advisory.ecosystem,
                    advisory.package,
                    json.dumps(advisory.ranges),
                    advisory.severity,
                    advisory.likelihood,
                    advisory.published_day,
                    advisory.exploited_day,
                ),
            )
            if opened_exposures:
                cur.executemany(
                    """
                    INSERT INTO exposures (
                        deployment_id, advisory_id, ecosystem, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
                            e.ecosystem,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                        )
                        for e in opened_exposures
                    ],
                )
            if new_spans:
                cur.executemany(
                    """
                    INSERT INTO exposure_history (
                        id, deployment_id, advisory_id, ecosystem, package, version,
                        opened_day, fix_by, valid_from_day, valid_until_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            s.span_id,
                            s.deployment_id,
                            s.advisory_id,
                            s.ecosystem,
                            s.package,
                            s.version,
                            s.opened_day,
                            s.fix_by,
                            s.valid_from_day,
                            s.valid_until_day,
                        )
                        for s in new_spans
                    ],
                )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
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
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE advisories SET exploited_day = ? WHERE advisory_id = ?",
                (exploited_day, advisory_id),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_scan(
        self,
        *,
        deployment_id: str,
        packages: dict[tuple[str, str], str],
        last_scan_day: int,
        closed_keys: list[tuple[str, str]],
        upserted_exposures: list[Exposure],
        deleted_span_ids: list[int],
        closed_spans: list[tuple[int, int]],
        updated_spans: list[tuple[str, int]],
        inserted_spans: list[ExposureHistorySpan],
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            encoded_pkgs = _encode_packages(packages)
            cur.execute(
                "UPDATE deployments SET packages_json = ?, last_scan_day = ? WHERE deployment_id = ?",
                (encoded_pkgs, last_scan_day, deployment_id),
            )
            cur.execute(
                "INSERT OR REPLACE INTO deployment_scan_history (deployment_id, day, packages_json) VALUES (?, ?, ?)",
                (deployment_id, last_scan_day, encoded_pkgs),
            )
            if closed_keys:
                cur.executemany(
                    "DELETE FROM exposures WHERE deployment_id = ? AND advisory_id = ?",
                    closed_keys,
                )
            if upserted_exposures:
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO exposures (
                        deployment_id, advisory_id, ecosystem, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
                            e.ecosystem,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                        )
                        for e in upserted_exposures
                    ],
                )
            if deleted_span_ids:
                cur.executemany(
                    "DELETE FROM exposure_history WHERE id = ?",
                    [(sid,) for sid in deleted_span_ids],
                )
            if closed_spans:
                cur.executemany(
                    "UPDATE exposure_history SET valid_until_day = ? WHERE id = ?",
                    [(until_day, sid) for sid, until_day in closed_spans],
                )
            if updated_spans:
                cur.executemany(
                    "UPDATE exposure_history SET version = ? WHERE id = ?",
                    updated_spans,
                )
            if inserted_spans:
                cur.executemany(
                    """
                    INSERT INTO exposure_history (
                        id, deployment_id, advisory_id, ecosystem, package, version,
                        opened_day, fix_by, valid_from_day, valid_until_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            s.span_id,
                            s.deployment_id,
                            s.advisory_id,
                            s.ecosystem,
                            s.package,
                            s.version,
                            s.opened_day,
                            s.fix_by,
                            s.valid_from_day,
                            s.valid_until_day,
                        )
                        for s in inserted_spans
                    ],
                )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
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
        criticality: int,
        windows: list[int],
        highest_day: int,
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
                INSERT OR REPLACE INTO deployment_settings_history (
                    deployment_id, day, criticality, windows_json
                ) VALUES (?, ?, ?, ?)
                """,
                (deployment_id, day, criticality, windows_json),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def persist_plan(
        self,
        *,
        plan: PlanRecord,
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO plans (day, slots, upgrades_json) VALUES (?, ?, ?)",
                (plan.day, plan.slots, json.dumps(plan.upgrades)),
            )
            cur.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('highest_accepted_day', ?)",
                (str(highest_day),),
            )
            self._insert_idempotency(cur, rec)
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
