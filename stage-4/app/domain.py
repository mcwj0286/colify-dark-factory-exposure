"""Domain types, 4-ecosystem version/range semantics, dependency graph `via`, and exact arithmetic for Exposure Stage 4."""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import re
from typing import Any, Callable


ECOSYSTEMS = ("plain", "wren", "heron", "crane")
ECOSYSTEM_SET = frozenset(ECOSYSTEMS)
LONGEST_VERSION = 64

_N = r"(?:0|[1-9][0-9]{0,8})"
PLAIN_RE = re.compile(rf"({_N})\.({_N})\.({_N})\Z")
_WREN_RE = re.compile(
    rf"({_N})\.({_N})\.({_N})(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?\Z"
)
_WREN_NUM_RE = re.compile(rf"{_N}\Z")
_HERON_RE = re.compile(
    rf"(?:({_N})!)?({_N}(?:\.{_N}){{0,4}})(?:(a|b|rc)({_N})|\.(post|dev)({_N}))?\Z"
)
_CRANE_RE = re.compile(rf"(?:({_N}):)?([0-9][0-9A-Za-z.+~]*)(?:-([0-9A-Za-z.+~]+))?\Z")
_CRANE_TEN_DIGITS_RE = re.compile(r"[0-9]{10}")
_CRANE_RUN_RE = re.compile(r"([^0-9]*)([0-9]*)")
_CRANE_END = ((0,), 0)
_HERON_RANK = {"dev": 0, "a": 1, "b": 2, "rc": 3, None: 4, "post": 5}

PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}\Z")
ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}\Z")

VersionKey = tuple[Any, ...]
RangeTuple = tuple[VersionKey | None, VersionKey | None]


class ApiError(Exception):
    """Structured HTTP error matching Stage 1/2 §4 contract."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


def _parse_plain(text: str) -> VersionKey:
    match = PLAIN_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid plain version: {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _parse_wren(text: str) -> VersionKey:
    match = _WREN_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid wren version: {text!r}")
    core = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    pre = match.group(4)
    if pre is None:
        return (core, 1, ())
    ids: list[tuple[int, int | str]] = []
    for ident in pre.split("."):
        if ident.isdigit():
            if _WREN_NUM_RE.fullmatch(ident) is None:
                raise ValueError(f"Invalid wren numeric pre-release id: {text!r}")
            ids.append((1, int(ident)))
        else:
            ids.append((0, ident))
    return (core, 0, tuple(ids))


def _parse_heron(text: str) -> VersionKey:
    match = _HERON_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"Invalid heron version: {text!r}")
    epoch, release, pre, pre_n, other, other_n = match.groups()
    numbers = [int(n) for n in release.split(".")]
    while numbers and numbers[-1] == 0:
        numbers.pop()
    kind, num = (pre, pre_n) if pre else (other, other_n)
    return (int(epoch or 0), tuple(numbers), _HERON_RANK[kind], int(num or 0))


def _crane_char_weight(ch: str) -> int:
    if ch == "~":
        return -1
    if ch == ".":
        return 300
    if ch == "+":
        return 301
    return ord(ch)


def _crane_part(text: str) -> tuple[Any, ...]:
    runs = [
        ((*map(_crane_char_weight, letters), 0), int(digits or 0))
        for letters, digits in _CRANE_RUN_RE.findall(text)
        if letters or digits
    ]
    return (*runs, _CRANE_END)


def _parse_crane(text: str) -> VersionKey:
    match = _CRANE_RE.fullmatch(text)
    if match is None or _CRANE_TEN_DIGITS_RE.search(text) is not None:
        raise ValueError(f"Invalid crane version: {text!r}")
    epoch, upstream, revision = match.groups()
    return (int(epoch or 0), _crane_part(upstream), _crane_part(revision or "0"))


_PARSERS = {
    "plain": _parse_plain,
    "wren": _parse_wren,
    "heron": _parse_heron,
    "crane": _parse_crane,
}


@functools.lru_cache(maxsize=65536)
def parse_version(ecosystem: str, text: str) -> VersionKey:
    """Parse version text in `ecosystem` into a canonical comparable tuple."""
    if (
        ecosystem not in _PARSERS
        or not isinstance(text, str)
        or not text.isascii()
        or len(text) > LONGEST_VERSION
    ):
        raise ValueError(f"Invalid {ecosystem!r} version: {text!r}")
    return _PARSERS[ecosystem](text)


def same_version(ecosystem: str, a: str, b: str) -> bool:
    """Return True iff `a` and `b` denote the same version in `ecosystem`."""
    return parse_version(ecosystem, a) == parse_version(ecosystem, b)


def parse_range_tuple(ecosystem: str, rng: dict[str, str | None]) -> RangeTuple:
    """Convert validated range dict into comparable version tuple pair."""
    intro_s = rng["introduced"]
    fixed_s = rng["fixed"]
    intro = parse_version(ecosystem, intro_s) if intro_s is not None else None
    fixed = parse_version(ecosystem, fixed_s) if fixed_s is not None else None
    return (intro, fixed)


def version_in_range(version: VersionKey, rng: RangeTuple) -> bool:
    """Return True iff version is inside [introduced, fixed)."""
    intro, fixed = rng
    if intro is not None and version < intro:
        return False
    if fixed is not None and version >= fixed:
        return False
    return True


def version_in_ranges(version: VersionKey, ranges: list[RangeTuple]) -> bool:
    """Return True iff version falls inside at least one range."""
    return any(version_in_range(version, r) for r in ranges)


def upgrade_slot_cost(upgrades: list[dict[str, str]]) -> int:
    """Compute Stage 2 slot cost: plain upgrades cost 1 each; shared non-plain target costs 1."""
    grouped: set[tuple[str, str, VersionKey]] = set()
    plain_count = 0
    for u in upgrades:
        eco = u["ecosystem"]
        if eco == "plain":
            plain_count += 1
        else:
            grouped.add((eco, u["package"], parse_version(eco, u["version"])))
    return plain_count + len(grouped)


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


def compute_via(
    packages: dict[tuple[str, str], str],
    get_requires: Callable[[str, str, VersionKey], list[tuple[str, RangeTuple]]],
) -> dict[tuple[str, str], list[str]]:
    """Compute sorted top-level package names reaching each running package on a deployment."""
    if not packages:
        return {}
    edges: dict[tuple[str, str], list[tuple[str, str]]] = {}
    required: set[tuple[str, str]] = set()
    for (eco, pkg), ver in packages.items():
        vkey = parse_version(eco, ver)
        targets: list[tuple[str, str]] = []
        for req_pkg, _ in get_requires(eco, pkg, vkey):
            tkey = (eco, req_pkg)
            if tkey in packages:
                targets.append(tkey)
                required.add(tkey)
        edges[(eco, pkg)] = targets

    via_sets: dict[tuple[str, str], set[str]] = {k: set() for k in packages}
    for top in sorted(set(packages) - required):
        top_name = top[1]
        seen: set[tuple[str, str]] = set()
        stack = [top]
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                via_sets[cur].add(top_name)
                stack.extend(edges[cur])
    return {k: sorted(names) for k, names in via_sets.items()}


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
    packages: dict[tuple[str, str], str] = field(default_factory=dict)
    last_scan_day: int | None = None
    freezes: list[tuple[int, int]] = field(default_factory=list)

    def is_frozen_on(self, day: int) -> bool:
        return any(start <= day <= until for start, until in self.freezes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "team_id": self.team_id,
            "criticality": self.criticality,
            "windows": list(self.windows),
            "packages": [
                {"ecosystem": eco, "package": pkg, "version": self.packages[(eco, pkg)]}
                for eco, pkg in sorted(self.packages)
            ],
            "last_scan_day": self.last_scan_day,
        }


@dataclass(frozen=True)
class AdvisoryRevision:
    advisory_id: str
    day: int
    seq: int
    ranges: list[dict[str, str | None]]
    range_tuples: list[RangeTuple]
    severity: int


@dataclass
class Advisory:
    advisory_id: str
    ecosystem: str
    package: str
    ranges: list[dict[str, str | None]]
    range_tuples: list[RangeTuple]
    severity: int
    likelihood: int
    published_day: int
    exploited_day: int | None = None
    published_seq: int = 0
    exploited_seq: int | None = None
    amended_day: int | None = None
    withdrawn_day: int | None = None
    withdrawn_seq: int | None = None
    revisions: list[AdvisoryRevision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "advisory_id": self.advisory_id,
            "ecosystem": self.ecosystem,
            "package": self.package,
            "ranges": [dict(r) for r in self.ranges],
            "severity": self.severity,
            "likelihood": self.likelihood,
            "published_day": self.published_day,
            "exploited_day": self.exploited_day,
            "amended_day": self.amended_day,
            "withdrawn_day": self.withdrawn_day,
        }

    def covering_at(
        self, day: int, seq: int, cutoff_seq: int | None = None
    ) -> tuple[list[RangeTuple], int] | None:
        """Return (range_tuples, severity) at moment (day, seq), or None if not covering."""
        if cutoff_seq is not None and self.published_seq > cutoff_seq:
            return None
        if (day, seq) < (self.published_day, self.published_seq):
            return None
        if self.withdrawn_day is not None:
            w_seq = self.withdrawn_seq if self.withdrawn_seq is not None else 0
            if (cutoff_seq is None or w_seq <= cutoff_seq) and (day, seq) >= (
                self.withdrawn_day,
                w_seq,
            ):
                return None
        target = (day, seq)
        for rev in reversed(self.revisions):
            if cutoff_seq is not None and rev.seq > cutoff_seq:
                continue
            if (rev.day, rev.seq) <= target:
                return (rev.range_tuples, rev.severity)
        return None

    def severity_on(self, read_day: int, cutoff_seq: int | None = None) -> int:
        """Return advisory severity at the end of `read_day` (respecting `cutoff_seq`)."""
        for rev in reversed(self.revisions):
            if cutoff_seq is not None and rev.seq > cutoff_seq:
                continue
            if rev.day <= read_day:
                return rev.severity
        return self.revisions[0].severity if self.revisions else self.severity


@dataclass(frozen=True)
class ReleaseRecord:
    ecosystem: str
    package: str
    version: str
    day: int
    requires: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ecosystem": self.ecosystem,
            "package": self.package,
            "version": self.version,
            "day": self.day,
            "requires": [
                {
                    "package": r["package"],
                    "range": {
                        "introduced": r["range"]["introduced"],
                        "fixed": r["range"]["fixed"],
                    },
                }
                for r in self.requires
            ],
        }


@dataclass
class Exposure:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    version: str
    opened_day: int
    fix_by: int

    def to_dict(
        self,
        exploited: bool,
        highest_accepted_day: int,
        via: list[str] | None = None,
        accepted_until: int | None = None,
    ) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "advisory_id": self.advisory_id,
            "ecosystem": self.ecosystem,
            "package": self.package,
            "version": self.version,
            "via": list(via) if via is not None else [],
            "opened_day": self.opened_day,
            "fix_by": self.fix_by,
            "exploited": exploited,
            "overdue": (highest_accepted_day > self.fix_by) and (accepted_until is None),
            "accepted_until": accepted_until,
        }


@dataclass
class SettingsHistoryEntry:
    deployment_id: str
    day: int
    criticality: int
    windows: list[int]
    seq: int = 0


@dataclass
class ScanHistoryEntry:
    deployment_id: str
    day: int
    packages: dict[tuple[str, str], str]
    seq: int = 0
    via_cache: dict[tuple[str, str], list[str]] | None = None


@dataclass
class ExposureEpisode:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    opened_day: int
    closed_day: int | None = None
    changes: list[tuple[int, str, list[str]]] = field(default_factory=list)


@dataclass(frozen=True)
class ImportedBaseEpisode:
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    version: str
    opened_day: int


@dataclass(frozen=True)
class AcceptanceRecord:
    deployment_id: str
    advisory_id: str
    from_day: int
    until_day: int
    seq: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "advisory_id": self.advisory_id,
            "from": self.from_day,
            "until": self.until_day,
        }


@dataclass
class ExposureHistorySpan:
    span_id: int
    deployment_id: str
    advisory_id: str
    ecosystem: str
    package: str
    version: str
    opened_day: int
    fix_by: int
    valid_from_day: int
    valid_until_day: int | None = None


@dataclass(frozen=True)
class FreezeRecord:
    deployment_id: str
    from_day: int
    until_day: int
    day: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "from": self.from_day,
            "until": self.until_day,
            "day": self.day,
        }


@dataclass(frozen=True)
class YankRecord:
    ecosystem: str
    package: str
    version: str
    day: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ecosystem": self.ecosystem,
            "package": self.package,
            "version": self.version,
            "day": self.day,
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
