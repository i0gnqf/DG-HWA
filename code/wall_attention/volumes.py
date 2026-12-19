import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import Tensor
from torch.utils.data import Dataset

from .geometry import PHASES, Image, Mask
from .registry import COMPONENTS, PERIODS, SITES, anniversary, study_month
from .settings import Plan

CLINICAL = ("age", "male", "smoker", "hypertension", "diabetes", "copd", "egfr", "diameter")
FLAGS = ("male", "smoker", "hypertension", "diabetes", "copd", "thrombus", "statin")


def binary(value: str) -> int:
    if value not in ("0", "1"):
        raise ValueError("Expected a binary flag")
    return int(value)


def safe_child(root: Path, value: str) -> Path:
    target = root / value
    if Path(value).is_absolute() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("File reference outside the study directory")
    return target


@dataclass(frozen=True)
class Participant:
    case: str
    site: str
    cohort: str
    component: str
    days: int
    competition: int | None
    rupture: int | None
    clinical: tuple[float, ...]
    thrombus: int
    statin: int
    month: int

    @property
    def event(self) -> int:
        return int(self.component != "none")

    @property
    def diameter(self) -> float:
        return self.clinical[-1]

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Participant":
        if not row["case"].strip():
            raise ValueError("Missing study code")
        site, cohort = row["site"], row["cohort"]
        if site not in SITES or cohort not in ("development", "external", "prospective"):
            raise ValueError("Unknown study population")
        if (cohort == "development" and site != "A") or (cohort == "external" and site != "B"):
            raise ValueError("Retrospective centre assignment mismatch")
        component = row["component"]
        if component not in COMPONENTS:
            raise ValueError("Unrecognized outcome")
        for flag in FLAGS:
            binary(row[flag])
        covariates = tuple(float(row[key]) for key in CLINICAL)
        if not np.isfinite(covariates).all() or covariates[0] < 18 or covariates[-1] < 30:
            raise ValueError("Invalid cohort measurements")
        day = int(row["days"])
        end = 366
        if row.get("index_date"):
            start = date.fromisoformat(row["index_date"])
            period = "prospective" if cohort == "prospective" else "retrospective"
            earliest, latest = PERIODS[period]
            if not earliest <= start <= latest:
                raise ValueError("Index date outside the cohort period")
            if period == "prospective" and study_month(start) != int(row["month"]):
                raise ValueError("Surveillance month disagrees with examination date")
            end = (anniversary(start, 12) - start).days
            if component == "none" and day != end:
                raise ValueError("Non-events need a complete observation period")
        if not 0 < day <= end:
            raise ValueError("Endpoint outside observation window")
        compete = int(row["competition_day"]) if row.get("competition_day") else None
        rupture = int(row["rupture_day"]) if row.get("rupture_day") else None
        if (component == "rupture") != (rupture is not None):
            raise ValueError("Rupture outcome and date disagree")
        if rupture is not None and not day <= rupture <= end:
            raise ValueError("Rupture timing inconsistent with first event")
        if compete is not None and not 0 < compete <= end:
            raise ValueError("Invalid competing event time")
        month = int(row.get("month") or 0)
        if cohort == "prospective" and not 1 <= month <= 15:
            raise ValueError("Invalid prospective month")
        return cls(
            row["case"],
            site,
            cohort,
            component,
            day,
            compete,
            rupture,
            covariates,
            binary(row["thrombus"]),
            binary(row["statin"]),
            month,
        )


@dataclass(frozen=True)
class Patient(Participant):
    crop: Path

    @classmethod
    def parse(cls, row: dict[str, str], root: Path) -> "Patient":
        clinical = Participant.from_row(row)
        if not row.get("crop"):
            raise ValueError("The imaging study requires a prepared CTA crop")
        return cls(**asdict(clinical), crop=safe_child(root, row["crop"]))


def read_index(path: Path) -> list[Patient]:
    with path.open(encoding="utf-8", newline="") as stream:
        cases = [Patient.parse(row, path.parent) for row in csv.DictReader(stream)]
    if not cases:
        raise ValueError("Missing index examinations")
    independent(cases)
    return cases


def independent(cases: Sequence[Patient]) -> None:
    people = {c.case for c in cases}
    files = {c.crop.resolve() for c in cases}
    if min(len(people), len(files)) != len(cases):
        raise ValueError("Duplicate patient or image across study rows")


class Split(NamedTuple):
    development: list[int]
    held: list[int]


def folds(cases: Sequence[Patient], plan: Plan) -> list[Split]:
    independent(cases)
    if any(c.site != "A" or c.cohort != "development" for c in cases):
        raise ValueError("Only retrospective A is eligible for optimization")
    count = plan.optimization.folds
    labels = np.array([c.event for c in cases], dtype=int)
    if np.bincount(labels, minlength=2).min() < count:
        raise ValueError("Each fold must contain both classes")
    split = StratifiedKFold(
        n_splits=count, shuffle=True, random_state=plan.engineering.split_seed
    )
    return [Split(train.tolist(), test.tolist()) for train, test in split.split(labels, labels)]


def load_crop(case: Patient, plan: Plan) -> tuple[Image, Mask]:
    with np.load(case.crop, allow_pickle=False) as data:
        image = data["image"].astype(np.float32)
        region = data["sac"]
        if data["spacing"].shape != (3,) or not np.allclose(data["spacing"], plan.scan.spacing):
            raise ValueError("Unexpected scan spacing")
        for mask in (region, data["aorta"]):
            if (
                mask.shape != plan.scan.shape
                or not mask.any()
                or not np.isin(mask, [0, 1]).all()
            ):
                raise ValueError("Missing or invalid vascular segmentation")
        if image.shape != (3, *plan.scan.shape):
            raise ValueError("Cropped volume shape mismatch")
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Expected finite percentile-scaled voxels")
    channels = [PHASES.index(key) for key in plan.phases]
    return image[channels], region.astype(bool)


def augment(image: Tensor, plan: Plan) -> Tensor:
    for axis in (1, 2, 3):
        if torch.rand(()) < 0.5:
            image = image.flip(axis)
    image = torch.rot90(image, int(torch.randint(4, ())), (1, 2))
    span = [a * b for a, b in zip(plan.scan.patch, plan.scan.windows[0], strict=True)]
    counts = [(n + w - 1) // w for n, w in zip(image.shape[1:], span, strict=True)]
    amplitude = plan.engineering.jitter
    noise = torch.empty((1, *counts)).uniform_(-amplitude, amplitude)
    for i, length in enumerate(span, 1):
        noise = noise.repeat_interleave(length, dim=i)
    x, y, z = plan.scan.shape
    return (image + noise[:, :x, :y, :z]).clamp(0, 1)


class Sample(NamedTuple):
    image: Tensor
    event: Tensor
    centre: Tensor


class Volumes(Dataset[Sample]):
    def __init__(self, cases: Sequence[Patient], plan: Plan, training: bool):
        self.plan = plan
        self.cases = cases
        self.randomize = training and plan.engineering.augmentation
        if training and any(c.cohort != "development" or c.site != "A" for c in cases):
            raise ValueError("Validation images cannot enter training")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> Sample:
        case = self.cases[index]
        voxels, _ = load_crop(case, self.plan)
        image = torch.from_numpy(voxels)
        if self.randomize:
            image = augment(image, self.plan)
        return Sample(
            image, torch.tensor(float(case.event)), torch.tensor(SITES.index(case.site))
        )
