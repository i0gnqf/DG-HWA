from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from math import isfinite
from typing import Any

COMPONENTS = ("rupture", "sign", "expansion", "none")
SITES = ("A", "B")
PERIODS = {
    "retrospective": (date(2016, 1, 1), date(2023, 12, 31)),
    "prospective": (date(2024, 3, 1), date(2025, 5, 31)),
}


def study_month(day: date) -> int:
    first, last = PERIODS["prospective"]
    if not first <= day <= last:
        raise ValueError("Exam outside the surveillance period")
    return (day.year - first.year) * 12 + day.month - first.month + 1


def anniversary(start: date, months: int) -> date:
    years, month = divmod(start.month - 1 + months, 12)
    year = start.year + years
    end_day = monthrange(year, month + 1)[1]
    return date(year, month + 1, min(start.day, end_day))


@dataclass(frozen=True)
class Exam:
    case: str
    exam: str
    site: str
    acquired: date
    follow_up: date
    age: float
    diameter: float
    infrarenal: bool
    mycotic: bool
    genetic: bool
    prior_open: bool
    surveillance: bool
    native: bool
    arterial: bool
    delayed: bool
    motion: bool
    mask_ok: bool
    thickness: float
    delay: float | None

    def __post_init__(self) -> None:
        if self.site not in SITES:
            raise ValueError("Unknown acquisition site")
        if not self.case or not self.exam:
            raise ValueError("Empty study code")
        values: tuple[float, ...] = (self.age, self.diameter, self.thickness)
        if self.delay is not None:
            values += (self.delay,)
        elif self.delayed:
            raise ValueError("A present delayed phase needs a recorded delay")
        if not all(isfinite(v) and v >= 0 for v in values):
            raise ValueError("Invalid examination measurements")
        if self.acquired > self.follow_up:
            raise ValueError("Follow-up predates the scan")

    def exclusion(self, period: str) -> str | None:
        start, stop = PERIODS[period]
        if not start <= self.acquired <= stop:
            return "outside_window"
        if period == "prospective" and not self.surveillance:
            return "not_surveillance"
        if self.age < 18 or self.diameter < 30 or not self.infrarenal:
            return "outside_population"
        if self.mycotic or self.genetic:
            return "aortopathy"
        if self.follow_up < anniversary(self.acquired, 12):
            return "short_follow_up"
        if self.prior_open:
            return "prior_open"
        if not self.delayed:
            return "missing_delayed"
        if not self.native or not self.arterial:
            return "missing_phase"
        if not self.mask_ok:
            return "mask_failure"
        if self.motion:
            return "motion"
        if self.delay != 70 or not 0 < self.thickness <= 1.25:
            return "protocol"
        return None


@dataclass(frozen=True)
class Selection:
    chosen: tuple[Exam, ...]
    excluded: dict[str, str]
    exam_counts: dict[str, int]
    repeats: int


def index_exams(exams: Iterable[Exam], period: str) -> Selection:
    by_case: dict[str, list[Exam]] = defaultdict(list)
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for scan in exams:
        if scan.exam in seen:
            raise ValueError("Repeated examination code")
        seen.add(scan.exam)
        by_case[scan.case].append(scan)
    chosen = []
    excluded = {}
    repeats = 0
    for case, records in sorted(by_case.items()):
        if len({r.site for r in records}) > 1:
            raise ValueError("Resolve cross-site duplicates before splitting")
        eligible = []
        reasons = []
        for scan in sorted(records, key=lambda item: (item.acquired, item.exam)):
            reason = scan.exclusion(period)
            counts[reason or "eligible"] += 1
            if reason is None:
                eligible.append(scan)
            else:
                reasons.append(reason)
        if eligible:
            chosen.append(eligible[0])
            repeats += len(eligible) - 1
        else:
            excluded[case] = reasons[0]
    return Selection(tuple(chosen), excluded, dict(counts), repeats)


@dataclass(frozen=True)
class FollowUp:
    observed: date
    diameter: float | None = None
    rupture: bool = False
    new_crescent: bool = False
    new_disruption: bool = False
    new_projection_mm: float = 0
    new_haematoma: bool = False
    repair: bool = False
    other_death: bool = False

    def __post_init__(self) -> None:
        if self.diameter is not None and not 0 < self.diameter < float("inf"):
            raise ValueError("Invalid follow-up diameter")
        if not 0 <= self.new_projection_mm < float("inf"):
            raise ValueError("Invalid projection size")

    def wall_sign(self) -> bool:
        findings = (
            self.new_crescent,
            self.new_disruption,
            self.new_projection_mm >= 5,
            self.new_haematoma,
        )
        return any(findings)


@dataclass(frozen=True)
class Outcome:
    component: str
    days: int
    censored: bool
    rupture_day: int | None

    @property
    def event(self) -> int:
        return int(self.component != "none")


def endpoint(index: Exam, visits: Iterable[FollowUp], competing: bool = False) -> Outcome:
    start = index.acquired
    middle = anniversary(start, 6)
    horizon = anniversary(start, 12)
    if index.follow_up < horizon:
        raise ValueError("Insufficient observation window")
    stop = horizon
    first: dict[str, date] = {}
    for visit in sorted(visits, key=lambda item: item.observed):
        day = visit.observed
        if day <= start:
            raise ValueError("Only incident findings after baseline are allowed")
        if day > stop:
            break
        if competing and (visit.repair or visit.other_death):
            stop = day
        if visit.rupture:
            first.setdefault("rupture", day)
        if visit.wall_sign():
            first.setdefault("sign", day)
        if visit.diameter is not None:
            growth = visit.diameter - index.diameter
            if growth >= 10 or (growth >= 5 and day <= middle):
                first.setdefault("expansion", day)
    diagnosis = next((name for name in COMPONENTS if name in first), "none")
    elapsed = (min(first.values(), default=stop) - start).days
    rupture_day = (first["rupture"] - start).days if "rupture" in first else None
    return Outcome(diagnosis, elapsed, stop < horizon and not first, rupture_day)


def resolve(left: str, right: str, adjudication: str | None) -> str:
    if left not in COMPONENTS or right not in COMPONENTS:
        raise ValueError("Unrecognized reader classification")
    if left == right:
        return left
    if adjudication is None or adjudication not in COMPONENTS:
        raise ValueError("Discordant classification needs adjudication")
    return adjudication


def agreement(left: Sequence[str], right: Sequence[str]) -> dict[str, int | float | None]:
    total = len(left)
    if total != len(right) or total == 0:
        raise ValueError("Paired reader data required")
    a = Counter(left)
    b = Counter(right)
    if (a.keys() | b.keys()) - set(COMPONENTS):
        raise ValueError("Invalid reader categories")
    equal = sum(x == y for x, y in zip(left, right, strict=True))
    expected = sum(a[k] * b[k] for k in COMPONENTS) / total**2
    kappa = (equal / total - expected) / (1 - expected) if expected < 1 else None
    return {"n": total, "concordant": equal, "kappa": kappa}


def adjudicate(index: Exam, visits: list[FollowUp], votes: Sequence[str]) -> dict[str, Any]:
    if len(votes) not in (2, 3):
        raise ValueError("Two readers and an optional adjudicator required")
    agreed = resolve(votes[0], votes[1], votes[2] if len(votes) == 3 else None)
    outcome = endpoint(index, visits)
    if agreed != outcome.component:
        raise ValueError("Reconcile adjudicated dates and findings before analysis")
    alternate = endpoint(index, visits, competing=True)
    return {
        "component": agreed,
        "event": outcome.event,
        "days": outcome.days,
        "rupture_day": outcome.rupture_day,
        "competing": asdict(alternate),
    }
