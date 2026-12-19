import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import Series, prepare, read_series
from .measures import Report
from .registry import Exam, FollowUp, adjudicate, agreement, index_exams, study_month
from .settings import Plan
from .storage import digest, save_report
from .volumes import FLAGS, Patient, binary, safe_child


def records(path: Path) -> Iterator[Report]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Invalid JSON record at line {number}")
            yield row


def boolean(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("Expected a JSON boolean")
    return value


@dataclass(frozen=True)
class SourceExam:
    scan: Exam
    archive: Path | None
    baseline: dict[str, float]
    votes: tuple[str, ...]
    observations: tuple[FollowUp, ...]

    @classmethod
    def parse(cls, row: Report, folder: Path) -> "SourceExam":
        fields = dict(row["exam"])
        fields["acquired"] = date.fromisoformat(fields["acquired"])
        fields["follow_up"] = date.fromisoformat(fields["follow_up"])
        for key in (
            "infrarenal",
            "mycotic",
            "genetic",
            "prior_open",
            "surveillance",
            "native",
            "arterial",
            "delayed",
            "motion",
            "mask_ok",
        ):
            boolean(fields[key])
        scan = Exam(**fields)
        archive = safe_child(folder, row["archive"]) if row.get("archive") else None
        observations = []
        for item in row.get("findings", []):
            entry = dict(item)
            entry["observed"] = date.fromisoformat(entry["observed"])
            for key in set(entry) - {"observed", "diameter", "new_projection_mm"}:
                boolean(entry[key])
            observations.append(FollowUp(**entry))
        return cls(
            scan,
            archive,
            row.get("baseline", {}),
            tuple(row.get("votes", [])),
            tuple(observations),
        )

    def load(self) -> Series:
        if self.archive is None:
            raise ValueError("No CTA archive for the eligible examination")
        series = read_series(self.archive)
        if (
            not np.isclose(series.thickness, self.scan.thickness)
            or self.scan.delay != series.delay
        ):
            raise ValueError("Acquisition metadata and CTA disagree")
        return series

    def screened(self, period: str) -> Exam:
        if self.scan.exclusion(period) is not None:
            return self.scan
        if self.archive is None:
            raise ValueError("Missing archive for a complete scan")
        with np.load(self.archive, allow_pickle=False) as data:
            native, arterial, delayed = (
                name in data for name in ("native", "arterial", "delayed")
            )
            masks = all(name in data and data[name].any() for name in ("sac", "aorta"))
            return replace(
                self.scan,
                native=native,
                arterial=arterial,
                delayed=delayed,
                mask_ok=masks,
                motion=bool(data["motion"].item()),
            )

    def label(self, cohort: str, filename: str) -> Report:
        baseline: Report = {key: binary(str(self.baseline[key])) for key in FLAGS}
        baseline["egfr"] = float(self.baseline["egfr"])
        exam = self.scan
        time = exam.acquired
        outcome = adjudicate(exam, list(self.observations), self.votes)
        competing = [
            (entry.observed - time).days
            for entry in self.observations
            if entry.repair or entry.other_death
        ]
        cutoff = min(competing) if competing else None
        if cutoff is not None and cutoff > outcome["days"]:
            cutoff = None
        return {
            **baseline,
            "case": exam.case,
            "site": exam.site,
            "cohort": cohort,
            "age": exam.age,
            "diameter": exam.diameter,
            "crop": filename,
            "days": outcome["days"],
            "component": outcome["component"],
            "rupture_day": outcome["rupture_day"],
            "competition_day": cutoff,
            "month": study_month(time) if cohort == "prospective" else 0,
        }


def read_sources(path: Path) -> dict[str, SourceExam]:
    table = {}
    for row in records(path):
        source = SourceExam.parse(row, path.parent)
        if source.scan.exam in table:
            raise ValueError("Examination code occurs more than once")
        table[source.scan.exam] = source
    return table


def save_index(folder: Path, rows: list[Report]) -> None:
    if not rows:
        raise ValueError("No qualifying examinations")
    with (folder / "index.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for item in rows:
            string_row = {k: str(v) if v is not None else "" for k, v in item.items()}
            Patient.parse(string_row, folder)
            writer.writerow(string_row)


def collect(path: Path, output: Path, cohort: str, plan: Plan) -> None:
    period = "prospective" if cohort == "prospective" else "retrospective"
    required = {"development": "A", "external": "B", "prospective": None}[cohort]
    sources = read_sources(path)
    if required and any(r.scan.site != required for r in sources.values()):
        raise ValueError("Wrong centre in retrospective intake")
    selection = index_exams((r.screened(period) for r in sources.values()), period)
    rows: list[Report] = []
    checksums = []
    first, second = [], []
    if output.exists():
        raise FileExistsError("Use a new directory for this intake")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        folder = Path(work)
        for number, exam in enumerate(selection.chosen):
            source = sources[exam.exam]
            filename = f"crop{number:06d}.npz"
            row = source.label(cohort, filename)
            prepared = prepare(source.load(), plan.scan.shape, plan.scan.spacing)
            prepared.save(folder / filename)
            checksums.append(digest(folder / filename))
            first.append(source.votes[0])
            second.append(source.votes[1])
            rows.append(row)
        if len(set(checksums)) != len(checksums):
            raise ValueError("The same volume occurs more than once")
        save_index(folder, rows)
        summary = {
            "cohort": cohort,
            "index_exams": len(rows),
            "repeat_exams": selection.repeats,
            "examination_flow": selection.exam_counts,
            "excluded_people": dict(Counter(selection.excluded.values())),
            "reader_agreement": agreement(first, second),
            "index_sha256": digest(folder / "index.csv"),
            "archive_sha256": checksums,
        }
        save_report(folder / "flow.json", summary)
        folder.rename(output)


def align_followup(path: Path, output: Path, plan: Plan) -> None:
    records_by_case: dict[str, list[SourceExam]] = defaultdict(list)
    for source in read_sources(path).values():
        records_by_case[source.scan.case].append(source)
    output.mkdir(parents=True, exist_ok=False)
    totals = Counter[str]()
    for group, items in enumerate(records_by_case.values()):
        sequence = sorted(items, key=lambda r: r.scan.acquired)
        if len(sequence) < 2:
            totals["no_repeat"] += 1
            continue
        reference = sequence[0].load()
        for visit, source in enumerate(sequence[1:], 1):
            registered = prepare(source.load(), plan.scan.shape, plan.scan.spacing, reference)
            registered.save(output / f"pair{group:06d}_visit{visit:03d}.npz")
            totals["registered"] += 1
        totals["series"] += 1
    save_report(output / "alignment.json", dict(totals))


def schema() -> Report:
    from dataclasses import fields

    return {
        "cohort_tables": {
            "exams.csv": [*[field.name for field in fields(Exam)], *FLAGS, "egfr"],
            "outcomes.csv": [
                "case",
                "exam",
                "component",
                "days",
                "rupture_day",
                "competition_day",
                "event",
            ],
            "images.csv": [
                "case",
                "exam",
                "native",
                "arterial",
                "delayed",
                "body",
                "aorta",
                "sac",
                "thrombus",
                "reference_wall",
            ],
        },
        "exam": [field.name for field in fields(Exam)],
        "baseline": [*FLAGS, "egfr"],
        "archive": "relative NPZ file",
        "votes": "two independent diagnoses and a third for disagreements",
        "findings": [field.name for field in fields(FollowUp)],
    }
