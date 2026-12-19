import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import calibrate
from .cohorts import outcomes
from .measures import Report, Vector, distribution, fraction, operating, validate
from .registry import COMPONENTS, SITES
from .volumes import Patient, binary

REASONS = ("missing_delayed", "mask_failure", "prior_open", "other")
ROLES = ("surgeon", "radiologist", "nurse")
ACTIONS = ("expedited_cta", "consultation")


def elapsed(value: str) -> float | None:
    if not value:
        return None
    duration = float(value)
    if not 0 <= duration < np.inf:
        raise ValueError("Expected nonnegative elapsed time")
    return duration


@dataclass(frozen=True)
class Encounter:
    case: str
    site: str
    exams: int
    component: str
    exclusion: str
    processing: float | None
    review: float | None
    reading: float | None
    role: str
    action: str
    delay: float | None
    override: bool
    reason: str
    harm: bool
    recorded_alert: bool | None = None

    @classmethod
    def parse(cls, row: dict[str, str]) -> "Encounter":
        record = cls(
            row["case"],
            row["site"],
            int(row["exams"]),
            row["component"],
            row["exclusion"],
            elapsed(row["cta_minutes"]),
            elapsed(row["review_minutes"]),
            elapsed(row["extra_minutes"]),
            row["role"],
            row["action"],
            elapsed(row["action_days"]),
            bool(binary(row["override"])),
            row["reason_code"],
            bool(binary(row["delayed_harm"])),
            bool(binary(row["recorded_alert"])) if row.get("recorded_alert") else None,
        )
        record.validate()
        return record

    def validate(self) -> None:
        if (
            not self.case
            or self.site not in SITES
            or self.exams < 1
            or self.component not in COMPONENTS
        ):
            raise ValueError("Invalid screening record")
        if self.exclusion and self.exclusion not in REASONS:
            raise ValueError("Unknown exclusion category")
        if bool(self.exclusion) != (self.processing is None):
            raise ValueError("Inconsistent score availability")
        if self.exclusion and (self.recorded_alert or self.review is not None):
            raise ValueError("Excluded patient has an alert record")
        if self.action and self.action not in ACTIONS:
            raise ValueError("Unknown clinical action")
        if self.role and self.role not in ROLES:
            raise ValueError("Unrecognized reviewing role")
        if self.override != bool(self.reason):
            raise ValueError("Override reason mismatch")
        if bool(self.action) != (self.delay is not None):
            raise ValueError("Clinical action date missing or unexpected")
        if self.review is None and (
            self.role or self.reading is not None or self.action or self.override
        ):
            raise ValueError("Missing review duration")

    def within(self, hours: float) -> bool:
        return self.review is not None and self.review <= hours * 60

    def action_in_week(self) -> bool:
        return self.delay is not None and self.delay <= 7


def read_encounters(path: Path) -> list[Encounter]:
    with path.open(encoding="utf-8", newline="") as stream:
        entries = [Encounter.parse(row) for row in csv.DictReader(stream)]
    if len({e.case for e in entries}) != len(entries) or not entries:
        raise ValueError("Expected one screening entry per eligible patient")
    return entries


def coverage(entries: Sequence[Encounter]) -> Report:
    unscored = [e for e in entries if e.exclusion]
    by_site = {}
    for name in SITES:
        included = [e for e in entries if e.site == name]
        by_site[name] = fraction(sum(not e.exclusion for e in included), len(included), 100)
    return {
        "patients": len(entries),
        "examinations": sum(e.exams for e in entries),
        "availability": fraction(len(entries) - len(unscored), len(entries), 100),
        "by_site": by_site,
        "unscored": dict(Counter(e.exclusion for e in unscored)),
        "unscored_events": fraction(
            sum(e.component != "none" for e in unscored), len(unscored), 100
        ),
    }


def delays(entries: Sequence[Encounter], field: str) -> Report:
    values = [getattr(e, field) for e in entries]
    return distribution(np.asarray([v for v in values if v is not None], dtype=float))


def workload(scored: Sequence[Encounter], alerts: Sequence[Encounter]) -> Report:
    actions = [entry for entry in alerts if entry.action_in_week()]
    overrides = sum(e.override for e in alerts)
    return {
        "cta_minutes": delays(scored, "processing"),
        "review_minutes": delays(alerts, "review"),
        "extra_minutes": delays(alerts, "reading"),
        "action_days": delays(actions, "delay"),
        "roles": dict(Counter(e.role or "unrecorded" for e in alerts)),
        "reviewed_24h": fraction(sum(e.within(24) for e in alerts), len(alerts), 100),
        "reviewed_72h": fraction(sum(e.within(72) for e in alerts), len(alerts), 100),
        "not_reviewed": sum(e.review is None for e in alerts),
        "action_7d": fraction(len(actions), len(alerts), 100),
        "actions": dict(Counter(e.action for e in actions)),
        "overrides": fraction(overrides, len(alerts), 100),
        "delayed_harm": sum(e.harm for e in alerts),
    }


def safety(
    cases: Sequence[Patient], score: Vector, threshold: float, logs: dict[str, Encounter]
) -> Report:
    y = outcomes(cases)
    counts = operating(y, score, threshold)
    misses = []
    early = overridden = 0
    for case, probability in zip(cases, score, strict=True):
        if probability < threshold:
            if case.event:
                misses.append(case)
        elif case.rupture is not None and case.rupture <= 30:
            early += 1
            overridden += int(logs[case.case].override)
    bands = np.digitize([c.diameter for c in misses], [50, 55])
    totals = np.bincount(bands, minlength=3)
    return {
        "operating": counts.metrics(),
        "missed_components": dict(Counter(c.component for c in misses)),
        "missed_by_diameter": dict(
            zip(("under_50", "50_to_under_55", "at_least_55"), totals.tolist(), strict=True)
        ),
        "ruptures_among_scored": sum(c.rupture is not None for c in cases),
        "ruptures_30d_above": early,
        "ruptures_30d_overridden": overridden,
    }


def variation(reference: Vector, observed: Vector, bins: int) -> float:
    if bins < 2:
        raise ValueError("Need at least two drift bins")
    vectors = []
    for score in (reference, observed):
        if not len(score) or not np.all((score >= 0) & (score <= 1)):
            raise ValueError("Invalid distribution")
        histogram = np.histogram(score, bins=bins, range=(0, 1))[0]
        vectors.append(histogram / len(score))
    return float(np.abs(vectors[0] - vectors[1]).sum() / 2)


def drift(
    cases: Sequence[Patient],
    score: Vector,
    reference: Vector,
    threshold: float,
    bins: int = 10,
) -> Report:
    y = outcomes(cases)
    validate(y, score, True)
    months = np.asarray([case.month for case in cases])
    series: list[Report] = []
    slopes = {}
    for month in range(1, 16):
        match = months == month
        if not match.any():
            series.append({"month": month, "n": 0})
            continue
        within = score[match]
        tv = variation(reference, within, bins)
        slope = calibrate(y[match], within)["slope"]
        trigger = tv >= 0.150 or (slope is not None and slope["value"] < 0.80)
        if month in (6, 12):
            cumulative = months <= month
            slopes[str(month)] = calibrate(y[cumulative], score[cumulative])["slope"]
        series.append(
            {
                "month": month,
                "n": len(within),
                "alert_rate": float((within >= threshold).mean()),
                "mean": float(within.mean()),
                "tv": tv,
                "slope": slope,
                "trigger": trigger if trigger or slope is not None else None,
            }
        )
    rates = [row["alert_rate"] for row in series if row["n"]]
    return {
        "months": series,
        "range": [min(rates), max(rates)],
        "overall_tv": variation(reference, score, bins),
        "reference_mean": float(reference.mean()),
        "observed_mean": float(score.mean()),
        "cumulative_slopes": slopes,
        "trigger_months": [row["month"] for row in series if row.get("trigger")],
    }


def historical(
    cases: Sequence[Patient],
    entries: Sequence[Encounter],
    score: Vector,
    reference: Vector,
    threshold: float,
) -> Report:
    logs = {e.case: e for e in entries}
    included = {e.case for e in entries if not e.exclusion}
    if included != {c.case for c in cases} or len(logs) != len(entries):
        raise ValueError("Scored cohort does not match screening records")
    if any(case.cohort != "prospective" for case in cases):
        raise ValueError("Historical audit requires prospective outcomes")
    scored, alerts = [], []
    for case, value in zip(cases, score, strict=True):
        record = logs[case.case]
        if case.site != record.site or case.component != record.component:
            raise ValueError("Outcome or centre mismatch in workflow record")
        if record.recorded_alert is not None and record.recorded_alert != bool(
            value >= threshold
        ):
            raise ValueError("Archived alert differs from the frozen comparison")
        scored.append(record)
        if value >= threshold:
            alerts.append(record)
        elif record.review is not None:
            raise ValueError("Review data do not correspond to the locked alert set")
    return {
        "screen": coverage(entries),
        "workload": workload(scored, alerts),
        "safety": safety(cases, score, threshold, logs),
        "drift": drift(cases, score, reference, threshold),
    }
