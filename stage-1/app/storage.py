"""Durable SQLite persistence layer for Exposure Stage 1."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from app.domain import (
    Advisory,
    Deployment,
    Exposure,
    IdempotencyRecord,
    PlanRecord,
    parse_range_tuple,
)


class SQLiteStorage:
    """Crash-safe WAL+FULL SQLite store for all Stage 1 state and idempotency records."""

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
                package TEXT NOT NULL,
                version TEXT NOT NULL,
                day INTEGER NOT NULL,
                PRIMARY KEY (package, version)
            );
            CREATE TABLE IF NOT EXISTS advisories (
                advisory_id TEXT PRIMARY KEY,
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
        role_tokens = {
            "feed": meta.get("feed_token"),
            "scanner": meta.get("scanner_token"),
            "ops": meta.get("ops_token"),
        }

        teams: dict[str, str] = {}
        for row in cur.execute("SELECT team_id, token FROM teams"):
            teams[row["team_id"]] = row["token"]

        used_tokens: set[str] = {
            row["token"] for row in cur.execute("SELECT token FROM used_tokens")
        }

        deployments: dict[str, Deployment] = {}
        for row in cur.execute(
            "SELECT deployment_id, team_id, criticality, windows_json, packages_json, last_scan_day FROM deployments"
        ):
            deployments[row["deployment_id"]] = Deployment(
                deployment_id=row["deployment_id"],
                team_id=row["team_id"],
                criticality=row["criticality"],
                windows=json.loads(row["windows_json"]),
                packages=json.loads(row["packages_json"]),
                last_scan_day=row["last_scan_day"],
            )

        releases: list[tuple[str, str, int]] = [
            (row["package"], row["version"], row["day"])
            for row in cur.execute("SELECT package, version, day FROM releases")
        ]

        advisories: dict[str, Advisory] = {}
        for row in cur.execute(
            "SELECT advisory_id, package, ranges_json, severity, likelihood, published_day, exploited_day FROM advisories"
        ):
            ranges = json.loads(row["ranges_json"])
            advisories[row["advisory_id"]] = Advisory(
                advisory_id=row["advisory_id"],
                package=row["package"],
                ranges=ranges,
                range_tuples=[parse_range_tuple(r) for r in ranges],
                severity=row["severity"],
                likelihood=row["likelihood"],
                published_day=row["published_day"],
                exploited_day=row["exploited_day"],
            )

        exposures: dict[tuple[str, str], Exposure] = {}
        for row in cur.execute(
            "SELECT deployment_id, advisory_id, package, version, opened_day, fix_by FROM exposures"
        ):
            exposures[(row["deployment_id"], row["advisory_id"])] = Exposure(
                deployment_id=row["deployment_id"],
                advisory_id=row["advisory_id"],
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
            "role_tokens": role_tokens,
            "teams": teams,
            "used_tokens": used_tokens,
            "deployments": deployments,
            "releases": releases,
            "advisories": advisories,
            "exposures": exposures,
            "plans": plans,
            "idempotency": idempotency,
        }

    def replace_all(
        self,
        *,
        highest_accepted_day: int,
        role_tokens: dict[str, str | None],
        teams: dict[str, str],
        used_tokens: set[str],
        deployments: dict[str, Deployment],
        releases: list[tuple[str, str, int]],
        advisories: dict[str, Advisory],
        exposures: dict[tuple[str, str], Exposure],
        plans: dict[int, PlanRecord],
        idempotency: dict[tuple[str, str], IdempotencyRecord],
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
                "advisories",
                "exposures",
                "plans",
                "idempotency",
            ):
                cur.execute(f"DELETE FROM {tbl};")

            meta_rows = [("highest_accepted_day", str(highest_accepted_day))]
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
                            json.dumps(d.packages),
                            d.last_scan_day,
                        )
                        for d in deployments.values()
                    ],
                )
            if releases:
                cur.executemany(
                    "INSERT INTO releases (package, version, day) VALUES (?, ?, ?)",
                    releases,
                )
            if advisories:
                cur.executemany(
                    """
                    INSERT INTO advisories (
                        advisory_id, package, ranges_json, severity, likelihood, published_day, exploited_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            a.advisory_id,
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
                        deployment_id, advisory_id, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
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
                    [
                        (p.day, p.slots, json.dumps(p.upgrades))
                        for p in plans.values()
                    ],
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
        package: str,
        version: str,
        day: int,
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "INSERT INTO releases (package, version, day) VALUES (?, ?, ?)",
                (package, version, day),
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
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                """
                INSERT INTO advisories (
                    advisory_id, package, ranges_json, severity, likelihood, published_day, exploited_day
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    advisory.advisory_id,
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
                        deployment_id, advisory_id, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                        )
                        for e in opened_exposures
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
        packages: dict[str, str],
        last_scan_day: int,
        closed_keys: list[tuple[str, str]],
        upserted_exposures: list[Exposure],
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE deployments SET packages_json = ?, last_scan_day = ? WHERE deployment_id = ?",
                (json.dumps(packages), last_scan_day, deployment_id),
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
                        deployment_id, advisory_id, package, version, opened_day, fix_by
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            e.deployment_id,
                            e.advisory_id,
                            e.package,
                            e.version,
                            e.opened_day,
                            e.fix_by,
                        )
                        for e in upserted_exposures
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
        criticality: int,
        windows: list[int],
        highest_day: int,
        rec: IdempotencyRecord,
    ) -> None:
        cur = self._begin()
        try:
            cur.execute(
                "UPDATE deployments SET criticality = ?, windows_json = ? WHERE deployment_id = ?",
                (criticality, json.dumps(windows), deployment_id),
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
