from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .ablation import readers, weighted_sets
from .geometry import Mask
from .intake import records
from .measures import Report, Vector, distribution
from .segmentation import MaskStudy, fit_masks, overlap
from .settings import Plan
from .spatial import map_measures
from .storage import read_report, save_report
from .volumes import safe_child


def train_segmentation(path: Path) -> None:
    data = read_report(path)
    study = MaskStudy(
        data["source"],
        data["reviewed"],
        frozenset(data["development_codes"]),
        frozenset(data["reviewed_codes"]),
        frozenset(data["held_out_codes"]),
    )
    fit_masks(study)


def binary_array(array: Vector) -> Mask:
    if array.ndim != 3 or not np.isin(array, [0, 1]).all():
        raise ValueError("Binary volumes are required")
    return array.astype(bool)


def mask_summary(path: Path, output: Path) -> None:
    measurements: dict[str, list[Report]] = defaultdict(list)
    seen = set()
    for record in records(path):
        if record["exam"] in seen:
            raise ValueError("Duplicate validation exam")
        seen.add(record["exam"])
        segmented = safe_child(path.parent, record["segmentation"])
        truth = safe_child(path.parent, record["reference"])
        if segmented.resolve() == truth.resolve():
            raise ValueError("A separate reference is required")
        with (
            np.load(segmented, allow_pickle=False) as actual,
            np.load(truth, allow_pickle=False) as target,
        ):
            spacing = tuple(target["spacing"].tolist())
            if not np.allclose(actual["spacing"], spacing):
                raise ValueError("Incompatible segmentation grids")
            for region in ("aorta", "sac", "thrombus", "vessel_tree"):
                if region not in target:
                    continue
                predicted = binary_array(actual[region])
                reference = binary_array(target[region])
                result = overlap(predicted, reference, spacing)
                measurements[region].append(asdict(result))
    if not measurements:
        raise ValueError("No mask comparisons")
    summary = {}
    for name, entries in measurements.items():
        scores = np.array([r["dice"] for r in entries if r["dice"] is not None])
        summary[name] = {
            "cases": len(entries),
            "both_empty": len(entries) - len(scores),
            "dice": distribution(scores),
            "mean_dice": float(scores.mean()) if len(scores) else None,
            "volume_bias_mm3": float(
                np.mean([r["segmented_mm3"] - r["reference_mm3"] for r in entries])
            ),
        }
    save_report(output, summary)


def wall_study(path: Path, output: Path, plan: Plan) -> None:
    findings: dict[str, list[float]] = defaultdict(list)
    for record in records(path):
        source = safe_child(path.parent, record["archive"])
        with np.load(source, allow_pickle=False) as data:
            weights = data["rollout"].astype(np.float64)
            region = binary_array(data["reference_wall"])
            metrics = map_measures(weights, region, plan)
            for key, value in metrics.items():
                findings[key].append(value)
    if not findings:
        raise ValueError("No adjudicated wall maps")
    save_report(output, {key: distribution(np.array(v)) for key, v in findings.items()})


def reader_panel(path: Path, output: Path, plan: Plan) -> None:
    with np.load(path, allow_pickle=False) as data:
        assessment = readers(
            data["labels"],
            data["model"],
            data["clinician"],
            data["team"],
            plan.analysis.replicates,
            plan.engineering.split_seed,
        )
        if "order" in data:
            ordering = data["order"]
            if ordering.shape != data["team"].shape or not np.isin(ordering, [0, 1]).all():
                raise ValueError("Invalid review order matrix")
            counts = ordering.sum(1)
            assessment["order_balance"] = {
                "min_unassisted_first": int(counts.min()),
                "max_unassisted_first": int(counts.max()),
                "balanced": bool(np.all(abs(2 * counts - ordering.shape[1]) <= 1)),
            }
    save_report(output, assessment)


def shift_audit(path: Path, output: Path) -> None:
    with np.load(path, allow_pickle=False) as data:
        y = data["development_labels"]
        reference = data["out_of_fold"]
        held = data["validation_labels"]
        score = data["frozen_score"]
        weights = data["reference_ratio"], data["validation_ratio"]
        constant = np.ones_like(y), np.ones_like(held)
        raw = weighted_sets(y, reference, held, score, *constant)
        corrected = weighted_sets(y, reference, held, score, *weights)
        ratios = weights[0].astype(float)
        effective = float(ratios.sum() ** 2 / np.square(ratios).sum())
    save_report(
        output,
        {"unweighted": raw, "weighted": corrected, "effective_calibration_size": effective},
    )
