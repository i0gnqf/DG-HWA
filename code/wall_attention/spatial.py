from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from torch import Tensor

from .geometry import Mask
from .measures import Report, Vector, distribution
from .segmentation import localization
from .settings import Plan
from .volumes import Patient


def expand_mass(weights: Vector, plan: Plan) -> Vector:
    if weights.shape != plan.scan.grid:
        raise ValueError("Rollout requires the original patch grid")
    if not np.isclose(weights.sum(), 1.0, atol=1e-5):
        raise ValueError("Rollout mass must sum to one")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("Invalid transport weights")
    result = weights
    for axis, factor in enumerate(plan.scan.patch):
        result = np.repeat(result, factor, axis=axis) / factor
    return result


def concentration(weights: Vector) -> Report:
    p = weights.ravel()
    positive = p[p > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    order = np.sort(p)[::-1]
    cumulative = np.cumsum(order)
    return {
        "effective_patch_count": float(np.exp(entropy)),
        "fraction_half_mass": float((np.searchsorted(cumulative, 0.5) + 1) / len(p)),
        "fraction_nine_tenths_mass": float((np.searchsorted(cumulative, 0.9) + 1) / len(p)),
    }


def overlap_at_mass(density: Vector, region: Mask, fraction: float) -> float:
    if not 0 < fraction < 1:
        raise ValueError("Use an interior attention fraction")
    ordered = np.sort(density.ravel())[::-1]
    position = np.searchsorted(np.cumsum(ordered), fraction)
    selected = density >= ordered[position]
    numerator = int((selected & region).sum())
    return 2 * numerator / (int(selected.sum()) + int(region.sum()))


def map_measures(weights: Vector, region: Mask, plan: Plan) -> dict[str, float]:
    if region.shape != plan.scan.shape or not region.any():
        raise ValueError("A reference wall in the cropped field is required")
    density = expand_mass(weights, plan)
    metrics = localization(density, region, plan.scan.spacing)
    metrics.update(concentration(weights))
    metrics["relative_mass"] = metrics["mass_on_wall"] / metrics["volume_fraction"]
    metrics["half_mass_dice"] = overlap_at_mass(density, region, 0.5)
    return metrics


@dataclass
class LocalizationAudit:
    plan: Plan
    offset: int = 0
    values: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    categories: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def observe(self, patients: Sequence[Patient], attention: Tensor) -> None:
        maps = attention.detach().double().cpu().numpy()
        if self.offset + len(maps) > len(patients):
            raise ValueError("Excess attention maps")
        for mass in maps:
            patient = patients[self.offset]
            self.offset += 1
            with np.load(patient.crop, allow_pickle=False) as record:
                if "reference_wall" not in record:
                    continue
                reference = record["reference_wall"]
                if not np.isin(reference, [0, 1]).all():
                    raise ValueError("Nonbinary reference annotation")
            metrics = map_measures(mass, reference.astype(bool), self.plan)
            for key, value in metrics.items():
                self.values[key].append(value)
            self.categories[patient.component].append(metrics["mass_on_wall"])

    def summary(self) -> Report:
        eligible = sum(len(records) for records in self.categories.values())
        by_outcome = {
            name: distribution(np.asarray(data)) for name, data in self.categories.items()
        }
        distributions = {
            key: distribution(np.asarray(data)) for key, data in self.values.items()
        }
        return {
            "evaluated": self.offset,
            "annotated": eligible,
            "unannotated": self.offset - eligible,
            "mass_by_endpoint": by_outcome,
            "measurements": distributions,
        }
