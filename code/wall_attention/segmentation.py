import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt

from .geometry import Mask, Spacing


@dataclass(frozen=True)
class Agreement:
    dice: float | None
    reference_mm3: float
    segmented_mm3: float
    precision: float | None
    recall: float | None


def overlap(mask: Mask, reference: Mask, spacing: Spacing) -> Agreement:
    if mask.shape != reference.shape or mask.ndim != 3:
        raise ValueError("Segmentations must share the same three-dimensional grid")
    if mask.dtype != bool or reference.dtype != bool:
        raise ValueError("Expected binary masks")
    voxel = float(np.prod(spacing))
    detected = int(mask.sum())
    expected = int(reference.sum())
    common = int((mask & reference).sum())
    total = expected + detected
    return Agreement(
        2 * common / total if total else None,
        expected * voxel,
        detected * voxel,
        common / detected if detected else None,
        common / expected if expected else None,
    )


def localization(
    mass: np.ndarray[tuple[int, ...], np.dtype[np.float64]], wall: Mask, spacing: Spacing
) -> dict[str, float]:
    if mass.shape != wall.shape or not wall.any():
        raise ValueError("Matching nonempty wall annotation required")
    if np.any(mass < 0) or not np.isfinite(mass).all() or mass.sum() <= 0:
        raise ValueError("Invalid attention weights")
    density = mass / mass.sum()
    distances = distance_transform_edt(~wall, sampling=spacing)
    peak = np.unravel_index(density.argmax(), density.shape)
    return {
        "mass_on_wall": float(density[wall].sum()),
        "volume_fraction": float(wall.mean()),
        "peak_distance_mm": float(distances[peak]),
        "weighted_distance_mm": float(np.sum(distances * density)),
    }


@dataclass(frozen=True)
class MaskStudy:
    source: str
    reviewed: str
    development_codes: frozenset[str]
    reviewed_codes: frozenset[str]
    held_out_codes: frozenset[str]

    def validate(self) -> None:
        if self.source == self.reviewed:
            raise ValueError("Use separate nnU-Net dataset names")
        for label in (self.source, self.reviewed):
            if (
                not label.startswith("Dataset")
                or not label[7:10].isdigit()
                or label[10:11] != "_"
            ):
                raise ValueError("Expected DatasetNNN_name")
            if not label.replace("_", "").isalnum():
                raise ValueError("Invalid dataset name")
        if not self.reviewed_codes or not self.reviewed_codes <= self.development_codes:
            raise ValueError("Reviewed scans must be development scans")
        if self.development_codes & self.held_out_codes:
            raise ValueError("Segmentation training leakage")


def image_codes(folder: Path) -> frozenset[str]:
    labels = frozenset(
        p.name.removesuffix(".nii.gz") for p in (folder / "labelsTr").glob("*.nii.gz")
    )
    inputs = frozenset(
        p.name.removesuffix(".nii.gz")[:-5] for p in (folder / "imagesTr").glob("*_????.nii.gz")
    )
    if not labels or labels != inputs or not (folder / "dataset.json").is_file():
        raise ValueError("Incomplete nnU-Net training pairs")
    return labels


def training_commands(study: MaskStudy, results: Path) -> Sequence[list[str]]:
    study.validate()
    base = study.source
    target = study.reviewed
    plans = "SacTransferPlans"
    model = (
        results
        / base
        / f"nnUNetTrainer__{plans}__3d_fullres"
        / "fold_all"
        / "checkpoint_final.pth"
    )
    return (
        ["nnUNetv2_plan_and_preprocess", "-d", target],
        ["nnUNetv2_extract_fingerprint", "-d", base],
        [
            "nnUNetv2_move_plans_between_datasets",
            "-s",
            target,
            "-t",
            base,
            "-sp",
            "nnUNetPlans",
            "-tp",
            plans,
        ],
        ["nnUNetv2_preprocess", "-d", base, "-plans_name", plans],
        ["nnUNetv2_train", base, "3d_fullres", "all", "-p", plans],
        ["nnUNetv2_train", target, "3d_fullres", "all", "-pretrained_weights", str(model)],
    )


def fit_masks(study: MaskStudy) -> None:
    raw = Path(os.environ["nnUNet_raw"])
    results = Path(os.environ["nnUNet_results"])
    study.validate()
    if image_codes(raw / study.source) != study.development_codes:
        raise ValueError("Segmentation source contains unauthorized examinations")
    if image_codes(raw / study.reviewed) != study.reviewed_codes:
        raise ValueError("Reviewed set disagrees with segmentation labels")
    for command in training_commands(study, results):
        subprocess.run(command, check=True)
