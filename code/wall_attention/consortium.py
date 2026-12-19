import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .cohorts import baseline
from .geometry import prepare
from .image_files import acquisition
from .intake import save_index
from .measures import Report
from .monitor import REASONS, read_encounters
from .registry import COMPONENTS, PERIODS, SITES, Exam, anniversary, index_exams, study_month
from .settings import PROTOCOL, Plan
from .storage import digest, read_report, save_report
from .tabulate import baseline_rows, write_rows
from .volumes import FLAGS, Participant, binary

type Row = dict[str, str]
type Key = tuple[str, str]
REPORTABLE = {
    "missing_delayed",
    "mask_failure",
    "prior_open",
    "motion",
    "missing_phase",
    "protocol",
}


def keyed_table(path: Path, required: Iterable[str]) -> dict[Key, Row]:
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headings = reader.fieldnames or []
        missing = {"case", "exam", *required} - set(headings)
        if missing or len(headings) != len(set(headings)):
            raise ValueError(f"Missing or duplicate columns in {path.name}: {sorted(missing)}")
        for item in reader:
            if None in item or None in item.values():
                raise ValueError("Ragged record in study export")
            row = {k: v.strip() for k, v in item.items()}
            key = (row["case"], row["exam"])
            if not all(key) or key in table:
                raise ValueError("Missing or duplicate case and exam pair")
            table[key] = row
    if not table:
        raise ValueError(f"No records in {path.name}")
    return table


def exam_from_row(row: Row) -> Exam:
    values: Report = {}
    for field in fields(Exam):
        key = field.name
        value = row[key]
        if key in ("case", "exam", "site"):
            values[key] = value
        elif key in ("acquired", "follow_up"):
            values[key] = date.fromisoformat(value)
        elif key == "delay" and not value:
            values[key] = None
        elif key in ("age", "diameter", "delay", "thickness"):
            values[key] = float(value)
        else:
            values[key] = bool(binary(value))
    return Exam(**values)


def cohort_name(exam: Exam) -> str | None:
    for period, (start, end) in PERIODS.items():
        if start <= exam.acquired <= end:
            if period == "prospective":
                return period
            return "development" if exam.site == "A" else "external"
    return None


@dataclass(frozen=True)
class Index:
    cohort: str
    exam: Exam
    visits: int
    exclusion: str

    @property
    def key(self) -> Key:
        return self.exam.case, self.exam.exam


def select_indices(scans: Sequence[Exam]) -> tuple[list[Index], Counter[str]]:
    groups: dict[str, list[Exam]] = defaultdict(list)
    owners: dict[str, str] = {}
    ids = set()
    exclusions: Counter[str] = Counter()
    for scan in scans:
        if scan.exam in ids:
            raise ValueError("Study examination codes must be globally unique")
        ids.add(scan.exam)
        cohort = cohort_name(scan)
        if cohort is None:
            exclusions["outside_window"] += 1
            continue
        period = "prospective" if cohort == "prospective" else "retrospective"
        reason = scan.exclusion(period)
        if reason and (period == "retrospective" or reason not in REPORTABLE):
            exclusions[reason] += 1
            continue
        if owners.setdefault(scan.case, cohort) != cohort:
            raise ValueError("Patient appears in multiple cohorts")
        groups[cohort].append(scan)
    results = []
    for name, records in groups.items():
        selection = index_exams(
            records, "prospective" if name == "prospective" else "retrospective"
        )
        count = Counter(scan.case for scan in records)
        for chosen in selection.chosen:
            results.append(Index(name, chosen, count[chosen.case], ""))
        if selection.excluded:
            first: dict[str, Exam] = {}
            for scan in sorted(records, key=lambda entry: (entry.acquired, entry.exam)):
                first.setdefault(scan.case, scan)
            for code, reason in selection.excluded.items():
                category = reason if reason in REASONS else "other"
                results.append(Index(name, first[code], count[code], category))
    if not results:
        raise ValueError("No patients in study windows")
    return results, exclusions


def validate_outcome(index: Index, outcome: Row) -> None:
    component = outcome["component"]
    if component not in COMPONENTS:
        raise ValueError("Unknown adjudicated endpoint")
    if outcome.get("event") and binary(outcome["event"]) != int(component != "none"):
        raise ValueError("Endpoint and event flag disagree")
    if outcome.get("site") and outcome["site"] != index.exam.site:
        raise ValueError("Outcome from a different site")


def index_row(index: Index, features: Row, outcome: Row) -> Row:
    scan = index.exam
    start = scan.acquired
    horizon = (anniversary(start, 12) - start).days
    duration = outcome.get("days", "")
    if not duration:
        if outcome["component"] != "none":
            raise ValueError("Missing date of first positive endpoint")
        duration = str(horizon)
    data = {
        "case": scan.case,
        "site": scan.site,
        "cohort": index.cohort,
        "age": str(scan.age),
        "diameter": str(scan.diameter),
        "component": outcome["component"],
        "days": duration,
        "competition_day": outcome.get("competition_day", ""),
        "rupture_day": outcome.get("rupture_day", ""),
        "month": str(study_month(start)) if index.cohort == "prospective" else "0",
        **{name: features[name] for name in (*FLAGS, "egfr")},
    }
    return data


def screening(indices: Sequence[Index], outcomes: dict[Key, Row]) -> list[Report]:
    return [
        {
            "case": item.exam.case,
            "site": item.exam.site,
            "exams": item.visits,
            "component": outcomes[item.key]["component"],
            "exclusion": item.exclusion,
        }
        for item in indices
        if item.cohort == "prospective"
    ]


def screening_counts(roster: list[Report]) -> Report:
    dropped = Counter(row["exclusion"] for row in roster if row["exclusion"])
    result = {
        "patients": len(roster),
        "exams": sum(r["exams"] for r in roster),
        "unscored_events": sum(
            bool(r["exclusion"]) and r["component"] != "none" for r in roster
        ),
        **{reason: dropped[reason] for reason in REASONS},
    }
    for site in SITES:
        selected = [row for row in roster if row["site"] == site]
        result[f"eligible_{site}"] = len(selected)
        result[f"scored_{site}"] = sum(not row["exclusion"] for row in selected)
    return result


def match_logs(path: Path, roster: list[Report]) -> None:
    actual = {e.case: e for e in read_encounters(path)}
    if actual.keys() != {row["case"] for row in roster}:
        raise ValueError("Workflow and screening patients do not match")
    for row in roster:
        item = actual[row["case"]]
        if any(
            getattr(item, key) != row[key]
            for key in ("site", "exams", "component", "exclusion")
        ):
            raise ValueError("Workflow and screening attributes disagree")


def summary_counts(values: Report) -> Report:
    result: Report = {"n": values["n"]}
    for field, entry in values.items():
        if field == "components":
            result.update({name: entry.get(name, 0) for name in COMPONENTS if name != "none"})
        elif field in ("diameter", "age"):
            for stat in ("mean", "sd"):
                value = entry[stat]
                result[f"{field}_{stat}"] = round(value, 1) if value is not None else None
        elif field != "n":
            result[field] = entry["numerator"]
    return result


def compare_publication(groups: Report, screen: Report) -> Report:
    reference = read_report(PROTOCOL / "reported_cohorts.json")
    recorded = {key: summary_counts(value["baseline"]) for key, value in groups.items()}
    if screen["patients"]:
        recorded["screening"] = screen
    expected = {**reference["cohorts"], "screening": reference["screening"]}
    checks: Report = {}
    for group, targets in expected.items():
        if group not in recorded:
            checks[group] = {"status": "NOT_RUN", "reason": "Group not supplied"}
            continue
        mismatches = {
            key: {"observed": recorded[group][key], "reported": target}
            for key, target in targets.items()
            if recorded[group][key] != target
        }
        checks[group] = {
            "status": "FAIL" if mismatches else "PASS",
            "comparisons": len(targets),
            "differences": mismatches,
        }
    return checks


def write_crops(
    folder: Path,
    source: Path,
    images: dict[Key, Row],
    indices: Sequence[Index],
    rows: dict[Key, Row],
    plan: Plan,
) -> Report:
    used = set()
    signatures = set()
    batches: dict[str, list[Report]] = defaultdict(list)
    for item in indices:
        if item.exclusion:
            continue
        if item.key not in images:
            raise ValueError("No image for a selected index examination")
        files = images[item.key]
        if files.get("site") and files["site"] != item.exam.site:
            raise ValueError("Imaging site differs from the patient index")
        selected = acquisition(source, files, item.exam)
        archive = prepare(selected, plan.scan.shape, plan.scan.spacing)
        identity = hashlib.sha256(archive.image.tobytes()).digest()
        if identity in signatures:
            raise ValueError("Identical cropped image in more than one record")
        signatures.add(identity)
        destination = folder / item.cohort
        destination.mkdir(exist_ok=True)
        batch = batches[item.cohort]
        filename = f"volume{len(batch):06d}.npz"
        archive.save(destination / filename)
        batch.append({**rows[item.key], "crop": filename})
        used.add(item.key)
    hashes = {}
    for name, entries in batches.items():
        save_index(folder / name, entries)
        hashes[name] = digest(folder / name / "index.csv")
    return {"prepared": len(used), "not_selected": len(images) - len(used), "indices": hashes}


def import_export(
    source: Path, destination: Path, plan: Plan, with_images: bool = False
) -> Report:
    if destination.exists():
        raise FileExistsError("Choose an unused cohort directory")
    required = [field.name for field in fields(Exam)]
    visits = keyed_table(source / "exams.csv", [*required, *FLAGS, "egfr"])
    endpoints = keyed_table(source / "outcomes.csv", ["component"])
    if endpoints.keys() - visits.keys():
        raise ValueError("An outcome has no matching examination")
    indices, discarded = select_indices([exam_from_row(row) for row in visits.values()])
    rows = {}
    participants: dict[str, list[Participant]] = defaultdict(list)
    for item in indices:
        if item.key not in endpoints:
            raise ValueError("Missing adjudicated outcome for an index exam")
        outcome = endpoints[item.key]
        validate_outcome(item, outcome)
        if not item.exclusion:
            row = index_row(item, visits[item.key], outcome)
            participants[item.cohort].append(
                Participant.from_row({**row, "index_date": item.exam.acquired.isoformat()})
            )
            rows[item.key] = row
    summaries = {name: {"baseline": baseline(group)} for name, group in participants.items()}
    roster = screening(indices, endpoints)
    counts = screening_counts(roster)
    files = ["exams.csv", "outcomes.csv"]
    if (source / "encounters.csv").exists():
        match_logs(source / "encounters.csv", roster)
        files.append("encounters.csv")
    result: Report = {
        "cohorts": summaries,
        "screening": counts,
        "excluded_exams": dict(discarded),
        "publication_comparison": compare_publication(summaries, counts),
        "workflow_checked": "encounters.csv" in files,
        "images": {"status": "NOT_RUN"},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        folder = Path(work)
        if with_images:
            images = keyed_table(source / "images.csv", [])
            if images.keys() - visits.keys():
                raise ValueError("An image has no matching examination")
            files.append("images.csv")
            result["images"] = {
                "status": "PASS",
                **write_crops(folder, source, images, indices, rows, plan),
            }
        result["input_sha256"] = {name: digest(source / name) for name in files}
        if summaries:
            write_rows(folder / "baseline.csv", baseline_rows(summaries))
        if roster:
            write_rows(folder / "roster.csv", roster)
        save_report(folder / "audit.json", result)
        folder.rename(destination)
    return result
