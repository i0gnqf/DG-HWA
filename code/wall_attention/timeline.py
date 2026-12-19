import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Sequence

from .intake import records
from .measures import Report
from .monitor import ACTIONS, ROLES, Encounter
from .tabulate import write_rows

KINDS = ("completed", "score", "alert", "review", "action", "override", "harm")


@dataclass(frozen=True)
class Entry:
    kind: str
    minutes: float
    role: str
    duration: float | None
    action: str
    reason: str

    @classmethod
    def parse(cls, record: Report) -> "Entry":
        kind = record["kind"]
        timestamp = float(record["minutes"])
        if kind not in KINDS:
            raise ValueError("Unknown historical event")
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Invalid relative timeline")
        role = record.get("role", "")
        duration = record.get("reading_minutes")
        reason = record.get("reason_code", "")
        action = record.get("action", "")
        if kind == "review":
            if role not in ROLES:
                raise ValueError("No coded reviewer group")
            if duration is not None and (not isfinite(duration) or duration < 0):
                raise ValueError("Invalid reading time")
        elif role or duration is not None:
            raise ValueError("Reviewer attributes on a non-review event")
        if kind == "action" and action not in ACTIONS:
            raise ValueError("Invalid intervention")
        if kind != "action" and action:
            raise ValueError("Unexpected intervention code")
        if (kind == "override") != bool(reason):
            raise ValueError("Missing or misplaced override reason")
        return cls(kind, timestamp, role, duration, action, reason)


@dataclass(frozen=True)
class Screen:
    case: str
    site: str
    exams: int
    component: str
    exclusion: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> "Screen":
        return cls(
            row["case"], row["site"], int(row["exams"]), row["component"], row["exclusion"]
        )


def first_of(entries: Sequence[Entry], kind: str) -> Entry | None:
    return next((e for e in entries if e.kind == kind), None)


def elapsed_minutes(start: Entry, end: Entry) -> float:
    if start.minutes > end.minutes:
        raise ValueError(f"{end.kind} precedes {start.kind}")
    return end.minutes - start.minutes


def timeline(screen: Screen, entries: Sequence[Entry]) -> Report:
    ordered = sorted(entries, key=lambda entry: entry.minutes)
    counts = Counter(e.kind for e in ordered)
    for key in ("completed", "score", "alert", "override"):
        if counts[key] > 1:
            raise ValueError(f"Duplicate index event {key}")
    completed = first_of(ordered, "completed")
    issued = first_of(ordered, "score")
    alert = first_of(ordered, "alert")
    reviewed = first_of(ordered, "review")
    intervention = first_of(ordered, "action")
    override = first_of(ordered, "override")
    harm = first_of(ordered, "harm")
    if completed is None:
        raise ValueError("No index completion event")
    if bool(screen.exclusion) != (issued is None):
        raise ValueError("Inconsistent screening and measurement record")
    if issued is None and alert is not None:
        raise ValueError("An unscored patient cannot have a recorded alert")
    if alert is None and any((reviewed, intervention, override, harm)):
        raise ValueError("Review record lacks an associated alert")
    if reviewed is None and (intervention or override):
        raise ValueError("A review decision requires a review")
    if issued and alert:
        elapsed_minutes(issued, alert)
    if alert and reviewed:
        elapsed_minutes(alert, reviewed)
    if reviewed and intervention:
        elapsed_minutes(reviewed, intervention)
    if reviewed and override:
        elapsed_minutes(reviewed, override)
    if alert and harm:
        elapsed_minutes(alert, harm)
    item: Report = {
        "case": screen.case,
        "site": screen.site,
        "exams": screen.exams,
        "component": screen.component,
        "exclusion": screen.exclusion,
        "cta_minutes": elapsed_minutes(completed, issued) if issued else None,
        "review_minutes": elapsed_minutes(issued, reviewed) if issued and reviewed else None,
        "extra_minutes": reviewed.duration if reviewed else None,
        "role": reviewed.role if reviewed else "",
        "action": intervention.action if intervention else "",
        "action_days": (
            elapsed_minutes(alert, intervention) / 1440 if alert and intervention else None
        ),
        "override": int(override is not None),
        "reason_code": override.reason if override else "",
        "delayed_harm": int(harm is not None),
        "recorded_alert": int(alert is not None),
    }
    parsed = {key: str(value) if value is not None else "" for key, value in item.items()}
    Encounter.parse(parsed)
    return item


def reduce_history(roster: Path, events: Path, output: Path) -> None:
    with roster.open(encoding="utf-8", newline="") as stream:
        people = [Screen.parse(row) for row in csv.DictReader(stream)]
    expected = {person.case for person in people}
    if len(expected) != len(people):
        raise ValueError("Multiple index records for a patient")
    data: dict[str, list[Entry]] = defaultdict(list)
    for row in records(events):
        case = row["case"]
        if case not in expected:
            raise ValueError("Unmatched historical event")
        data[case].append(Entry.parse(row))
    write_rows(output, (timeline(person, data[person.case]) for person in people))
