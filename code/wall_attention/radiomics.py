from collections.abc import Sequence
from itertools import product
from math import pi

import numpy as np
from scipy.ndimage import binary_erosion
from sklearn.ensemble import GradientBoostingClassifier

from .geometry import Image, Mask, Spacing
from .measures import Vector
from .settings import Plan
from .volumes import Patient, load_crop


def shape_features(mask: Mask, spacing: Spacing) -> dict[str, float]:
    indices = np.argwhere(mask)
    physical = indices * np.asarray(spacing)
    lengths = np.ptp(physical, axis=0) + spacing
    voxel = float(np.prod(spacing))
    volume = float(len(indices) * voxel)
    padded = np.pad(mask.astype(np.int8), 1)
    area = 0.0
    for axis, step in enumerate(spacing):
        transitions = np.abs(np.diff(padded, axis=axis))
        area += float(transitions.sum()) * voxel / step
    covariance = np.cov(physical.T, bias=True)
    roots = np.linalg.eigvalsh(covariance).clip(min=0)
    return {
        "volume": volume,
        "surface": area,
        "surface_volume_ratio": area / volume,
        "sphericity": (36 * pi * volume**2) ** (1 / 3) / area,
        "elongation": float(np.sqrt(roots[1] / max(roots[2], 1e-10))),
        "flatness": float(np.sqrt(roots[0] / max(roots[2], 1e-10))),
        "box_fraction": float(volume / lengths.prod()),
        "axial_extent": float(lengths[2]),
    }


def statistics(values: Image) -> dict[str, float]:
    low, q1, median, q3, high = np.percentile(values, [10, 25, 50, 75, 90])
    centered = values - values.mean()
    scale = max(1e-8, float(values.std()))
    standardized = centered / scale
    bins = np.histogram(values, bins=32, range=(0, 1))[0]
    frequencies = bins[bins > 0] / len(values)
    return {
        "mean": float(values.mean()),
        "variance": float(values.var()),
        "skewness": float(np.mean(standardized**3)),
        "kurtosis": float(np.mean(standardized**4) - 3),
        "energy": float(np.square(values).sum()),
        "uniformity": float(frequencies @ frequencies),
        "entropy": float(-np.sum(frequencies * np.log2(frequencies))),
        "mad": float(np.abs(centered).mean()),
        "median": float(median),
        "interquartile_range": float(q3 - q1),
        "central_range": float(high - low),
    }


def neighbors(image: Image, mask: Mask, bins: int) -> Vector:
    levels = np.minimum(bins - 1, (image * bins).astype(int))
    matrix = np.zeros((bins, bins), dtype=float)
    for direction in product((-1, 0, 1), repeat=3):
        if direction <= (0, 0, 0):
            continue
        left = tuple(
            slice(max(0, -d), n - max(0, d))
            for d, n in zip(direction, image.shape, strict=True)
        )
        right = tuple(
            slice(max(0, d), n - max(0, -d))
            for d, n in zip(direction, image.shape, strict=True)
        )
        shared = mask[left] & mask[right]
        pairs = levels[left][shared] * bins + levels[right][shared]
        matrix += np.bincount(pairs, minlength=bins * bins).reshape(bins, bins)
    if not matrix.sum():
        raise ValueError("Sac contains no neighboring voxels")
    return np.asarray((matrix + matrix.T) / (2 * matrix.sum()), dtype=float)


def texture(image: Image, mask: Mask) -> dict[str, float]:
    co = neighbors(image, mask, 32)
    i, j = np.indices(co.shape)
    difference = np.abs(i - j)
    marginal = co.sum(axis=1)
    mu = float(np.sum(marginal * np.arange(len(marginal))))
    variance = float(np.sum(co * (i - mu) ** 2))
    joint = co[co > 0]
    return {
        "contrast": float(np.sum(co * difference**2)),
        "correlation": float(np.sum(co * (i - mu) * (j - mu)) / max(variance, 1e-10)),
        "homogeneity": float(np.sum(co / (1 + difference**2))),
        "dissimilarity": float(np.sum(co * difference)),
        "joint_entropy": float(-np.sum(joint * np.log2(joint))),
        "angular_second_moment": float(np.sum(co**2)),
        "maximum_probability": float(co.max()),
    }


def describe(case: Patient, plan: Plan) -> dict[str, float]:
    image, mask = load_crop(case, plan)
    if mask.sum() < 2:
        raise ValueError("Too few sac voxels")
    features = shape_features(mask, plan.scan.spacing)
    shell = mask & ~binary_erosion(mask)
    for name, phase in zip(plan.phases, image, strict=True):
        descriptors = statistics(phase[mask]) | texture(phase, mask)
        descriptors["boundary_mean"] = float(phase[shell].mean())
        features.update({f"{name}_{key}": value for key, value in descriptors.items()})
    return features


def feature_table(cases: Sequence[Patient], plan: Plan) -> Vector:
    rows = [describe(case, plan) for case in cases]
    order = sorted(rows[0])
    return np.asarray([[r[name] for name in order] for r in rows], dtype=float)


def boosted(training: Vector, outcomes: list[int], held: Vector, seed: int) -> Vector:
    learner = GradientBoostingClassifier(
        random_state=seed, n_estimators=100, max_depth=3, learning_rate=0.1
    )
    learner.fit(training, outcomes)
    return np.asarray(learner.predict_proba(held)[:, 1], dtype=float)
