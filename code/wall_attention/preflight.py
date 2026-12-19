import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from .cohorts import outcomes
from .experiment import Sources
from .geometry import PHASES, Image, Mask
from .measures import Report, distribution
from .settings import Plan
from .storage import digest, save_report
from .volumes import Patient, folds, independent, load_crop, read_index


def border_contact(mask: Mask) -> dict[str, bool]:
    faces = {}
    for axis, name in enumerate(("x", "y", "z")):
        faces[name + "_low"] = bool(np.take(mask, 0, axis=axis).any())
        faces[name + "_high"] = bool(np.take(mask, -1, axis=axis).any())
    return faces


def connected_volume(mask: Mask) -> float:
    components, count = label(mask)
    if count == 0:
        raise ValueError("Empty sac segmentation")
    volumes = np.bincount(components.ravel())[1:]
    return float(volumes.max() / volumes.sum())


def phase_quality(phase: Image, region: Mask) -> Report:
    voxels = phase[region]
    q1, q3 = np.percentile(voxels, [25, 75])
    return {
        "sac_mean": float(voxels.mean()),
        "sac_iqr": float(q3 - q1),
        "sac_low_clip": float(np.mean(voxels == 0)),
        "sac_high_clip": float(np.mean(voxels == 1)),
        "constant_in_sac": bool(np.ptp(voxels) == 0),
    }


def volume_quality(cases: Sequence[Patient], plan: Plan, seen: set[str]) -> Report:
    border: Counter[str] = Counter()
    clipped = 0
    size, continuity = [], []
    metrics: dict[str, list[Report]] = {phase: [] for phase in plan.phases}
    bytes_on_disk = 0
    identical = 0
    for case in cases:
        image, region = load_crop(case, plan)
        token = hashlib.sha256(image.tobytes(order="C")).hexdigest()
        if token in seen:
            raise ValueError("Repeated voxel arrays under different study records")
        seen.add(token)
        bytes_on_disk += case.crop.stat().st_size
        faces = border_contact(region)
        border.update(key for key, value in faces.items() if value)
        clipped += int(any(faces.values()))
        size.append(float(region.sum() * np.prod(plan.scan.spacing)))
        continuity.append(connected_volume(region))
        if len({hashlib.sha256(channel.tobytes()).digest() for channel in image}) != len(image):
            identical += 1
        for key, phase in zip(plan.phases, image, strict=True):
            metrics[key].append(phase_quality(phase, region))
    summaries: Report = {}
    for phase, observations in metrics.items():
        summaries[phase] = {
            key: distribution(np.array([item[key] for item in observations]))
            for key in ("sac_mean", "sac_iqr", "sac_low_clip", "sac_high_clip")
        }
        summaries[phase]["constant"] = sum(item["constant_in_sac"] for item in observations)
    return {
        "archive_bytes": bytes_on_disk,
        "touching_any_face": clipped,
        "contacts": dict(border),
        "sac_volume_mm3": distribution(np.asarray(size)),
        "largest_component_fraction": distribution(np.asarray(continuity)),
        "identical_phase_count": identical,
        "channels": summaries,
    }


def partition_quality(cases: Sequence[Patient], plan: Plan) -> list[Report]:
    labels = outcomes(cases)
    results = []
    for number, split in enumerate(folds(cases, plan)):
        dev = labels[split.development]
        held = labels[split.held]
        batches, tail = divmod(len(dev), plan.optimization.batch)
        step_count = batches + int(tail > 0)
        results.append(
            {
                "fold": number,
                "training": len(dev),
                "training_events": int(dev.sum()),
                "validation": len(held),
                "validation_events": int(held.sum()),
                "batches_per_epoch_single_device": step_count,
                "last_partial_batch": tail,
                "expected_updates_per_seed": plan.optimization.epochs * step_count,
                "centres": sorted({cases[index].site for index in split.development}),
            }
        )
    return results


def inspect_study(sources: Sources, plan: Plan, output: Path) -> None:
    paths = {"development": sources.development, "external": sources.external}
    if sources.prospective is not None:
        paths["prospective"] = sources.prospective
    groups = {key: read_index(path) for key, path in paths.items()}
    independent([patient for cases in groups.values() for patient in cases])
    fingerprints: set[str] = set()
    results: Report = {}
    for cohort, group in groups.items():
        if any(c.cohort != cohort for c in group):
            raise ValueError("Cohort membership mismatch")
        count = len(group)
        events = sum(case.event for case in group)
        if events == 0 or events == count:
            raise ValueError("Discrimination requires both classes")
        results[cohort] = {
            "index_sha256": digest(paths[cohort]),
            "patients": count,
            "events": events,
            "centres": dict(Counter(c.site for c in group)),
            "images": volume_quality(group, plan, fingerprints),
        }
    report = {
        "cohorts": results,
        "folds": partition_quality(groups["development"], plan),
        "all_phases": plan.phases == PHASES,
        "cross_centre_adversarial_contrast": len(results["development"]["centres"]) > 1,
    }
    save_report(output, report)
