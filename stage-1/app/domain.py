"""Domain types, version/range semantics, and exact arithmetic for Exposure Stage 1."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


VERSION_RE = re.compile(r"^(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\Z")
PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}\Z")
ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}\Z")

VersionTuple = tuple[int, int, int]
RangeTuple = tuple[VersionTuple | None, VersionTuple | None]


class ApiError(Exception):
    """Structured HTTP error matching Stage 1 §4 contract."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


def parse_version(text: str) -> VersionTuple:
    """Parse MAJOR.MINOR.PATCH string into comparable 3-int tuple."""
    match = VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"Invalid version: {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def parse_range_tuple(rng: dict[str, str | None]) -> RangeTuple:
    """Convert validated range dict into comparable version tuple pair."""
    intro_s = rng["introduced"]
    fixed_s = rng["fixed"]
    intro = parse_version(intro_s) if intro_s is not None else None
    fixed = parse_version(fixed_s) if fixed_s is not None else None
    return (intro, fixed)


def version_in_range(version: VersionTuple, rng: RangeTuple) -> bool:
    """Return True iff version is inside [introduced, fixed)."""
    intro, fixed = rng
    if intro is not None and version < intro:
        return False
    if fixed is not None and version >= fixed:
        return False
    return True


def version_in_ranges(version: VersionTuple, ranges: list[RangeTuple]) -> bool:
    """Return True iff version falls inside at least one range."""
    return any(version_in_range(version, r) for r in ranges)


def fix_by_delta(severity: int) -> int:
    """Return SLA days from opened_day based on §9 severity tiers."""
    if severity >= 90:
        return 7
    if severity >= 70:
        return 30
    if severity >= 40:
        return 90
    return 180


def exposure_weight(
    criticality: int,
    severity: int,
    exploited_day: int | None,
    fix_by: int,
    day: int,
) -> int:
    """Compute exact integer exposure weight on day `d` per §11."""
    exploited_mult = 10 if (exploited_day is not None and exploited_day <= day) else 1
    overdue_mult = 5 if day > fix_by else 1
    return criticality * severity * exploited_mult * overdue_mult


@dataclass(frozen=True)
class CallerIdentity:
    """Authenticated caller identity (independent of rotating bearer token)."""

    caller_id: str  # "feed", "scanner", "ops", or f"team:{team_id}"
    role: str  # "feed", "scanner", "ops", or "team"
    team_id: str | None = None


@dataclass
class Deployment:
    deployment_id: str
    team_id: str
    criticality: int
    windows: list[int]
    packages: dict[str, str] = field(default_factory=dict)
    last_scan_day: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "team_id": self.team_id,
            "criticality": self.criticality,
            "windows": list(self.windows),
            "packages": [
                {"package": pkg, "version": self.packages[pkg]}
                for pkg in sorted(self.packages)
            ],
            "last_scan_day": self.last_scan_day,
        }


@dataclass
class Advisory:
    advisory_id: str
    package: str
    ranges: list[dict[str, str | None]]
    range_tuples: list[RangeTuple]
    severity: int
    likelihood: int
    published_day: int
    exploited_day: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "advisory_id": self.advisory_id,
            "package": self.package,
            "ranges": [dict(r) for r in self.ranges],
            "severity": self.severity,
            "likelihood": self.likelihood,
            "published_day": self.published_day,
            "exploited_day": self.exploited_day,
        }


@dataclass
class Exposure:
    deployment_id: str
    advisory_id: str
    package: str
    version: str
    opened_day: int
    fix_by: int

    def to_dict(self, exploited: bool, highest_accepted_day: int) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "advisory_id": self.advisory_id,
            "package": self.package,
            "version": self.version,
            "opened_day": self.opened_day,
            "fix_by": self.fix_by,
            "exploited": exploited,
            "overdue": highest_accepted_day > self.fix_by,
        }


@dataclass
class PlanRecord:
    day: int
    slots: int
    upgrades: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "slots": self.slots,
            "upgrades": [dict(u) for u in self.upgrades],
        }


@dataclass(frozen=True)
class IdempotencyRecord:
    caller_id: str
    key: str
    path: str
    canonical_body: str
    status: int
    response_body: str
