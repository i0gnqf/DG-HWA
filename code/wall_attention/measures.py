from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import ceil, sqrt
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

type Vector = NDArray[np.float64]
type Labels = NDArray[np.int64]
type Report = dict[str, Any]
Z = NormalDist().inv_cdf(0.975)


def validate(y: Labels, score: Vector, probability: bool = False) -> None:
    if y.ndim != 1 or y.size == 0 or score.shape != y.shape:
        raise ValueError("Expected paired nonempty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all():
        raise ValueError("Invalid labels or nonfinite scores")
    if probability and (score.min() < 0 or score.max() > 1):
        raise ValueError("Expected a probability score")


@dataclass(frozen=True)
class Estimate:
    value: float
    lower: float
    upper: float

    def record(self) -> Report:
        return asdict(self)


def wilson(successes: int, n: int) -> Estimate | None:
    if not 0 <= successes <= n:
        raise ValueError("Invalid number of successes")
    if n == 0:
        return None
    p = successes / n
    denominator = 1 + Z * Z / n
    midpoint = (p + Z**2 / (2 * n)) / denominator
    half = Z * sqrt(p * (1 - p) / n + Z**2 / (4 * n * n)) / denominator
    return Estimate(p, max(0.0, midpoint - half), min(1.0, midpoint + half))


def fraction(numerator: int, denominator: int, factor: float = 1.0) -> Report:
    estimate = wilson(numerator, denominator)
    result: Report = {"numerator": numerator, "denominator": denominator}
    if estimate is None:
        return {**result, "value": None, "lower": None, "upper": None}
    return {**result, **{key: factor * x for key, x in estimate.record().items()}}


def auc(y: Labels, score: Vector) -> float:
    validate(y, score)
    n = int(y.sum())
    m = len(y) - n
    if not m or not n:
        raise ValueError("AUROC requires events and non-events")
    total = float(rankdata(score)[y == 1].sum())
    return (total - n * (n + 1) / 2) / (m * n)


def discrimination(y: Labels, score: Vector) -> Estimate:
    area = auc(y, score)
    events = int(y.sum())
    controls = len(y) - events
    q1 = area / (2 - area)
    q2 = 2 * area**2 / (1 + area)
    variance = area * (1 - area)
    variance += (events - 1) * (q1 - area**2)
    variance += (controls - 1) * (q2 - area**2)
    se = sqrt(max(0.0, variance / (events * controls)))
    return Estimate(area, max(0.0, area - Z * se), min(1.0, area + Z * se))


def bootstrap_indices(y: Labels, repeats: int, seed: int) -> Iterator[Labels]:
    if repeats < 1 or len(np.unique(y)) != 2:
        raise ValueError("Bootstrap requires two classes and positive replicates")
    rng = np.random.default_rng(seed)
    accepted = 0
    for _ in range(100 * repeats):
        index = rng.integers(0, len(y), size=len(y), dtype=np.int64)
        if 0 < y[index].sum() < len(y):
            yield index
            accepted += 1
        if accepted == repeats:
            return
    raise RuntimeError("Unable to draw enough paired samples")


def percentile(value: float, samples: list[float]) -> Estimate:
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return Estimate(value, float(lower), float(upper))


def paired(y: Labels, current: Vector, previous: Vector, repeats: int, seed: int) -> Estimate:
    difference = auc(y, current) - auc(y, previous)
    values = []
    for ix in bootstrap_indices(y, repeats, seed):
        values.append(auc(y[ix], current[ix]) - auc(y[ix], previous[ix]))
    return percentile(difference, values)


def independent_difference(
    y: Labels, score: Vector, other_y: Labels, other: Vector, repeats: int, seed: int
) -> Estimate:
    estimates = []
    left = bootstrap_indices(y, repeats, seed)
    right = bootstrap_indices(other_y, repeats, seed + 1)
    for a, b in zip(left, right, strict=True):
        estimates.append(auc(y[a], score[a]) - auc(other_y[b], other[b]))
    return percentile(auc(y, score) - auc(other_y, other), estimates)


def lock_cut(y: Labels, score: Vector, target: float) -> float:
    validate(y, score)
    positive = np.sort(score[y == 1])
    if not len(positive) or not 0 < target <= 1:
        raise ValueError("Invalid sensitivity target or absent positives")
    rank = ceil(target * len(positive))
    return float(positive[-rank])


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def alerts(self) -> int:
        return self.tp + self.fp

    def metrics(self) -> Report:
        return {
            "confusion": asdict(self),
            "sensitivity": fraction(self.tp, self.tp + self.fn),
            "specificity": fraction(self.tn, self.tn + self.fp),
            "ppv": fraction(self.tp, self.alerts),
            "npv": fraction(self.tn, self.tn + self.fn),
            "alert_percent": fraction(self.alerts, self.total, 100),
            "false_per_100": fraction(self.fp, self.total, 100),
        }


def operating(y: Labels, score: Vector, threshold: float) -> Counts:
    validate(y, score)
    if not np.isfinite(threshold):
        raise ValueError("Nonfinite threshold")
    called = score >= threshold
    event = y == 1
    return Counts(
        int((called & event).sum()),
        int((called & ~event).sum()),
        int((~called & event).sum()),
        int((~called & ~event).sum()),
    )


def reclassification(
    y: Labels, before: Vector, after: Vector, old: float, new: float
) -> Report:
    a = operating(y, before, old)
    b = operating(y, after, new)
    change = (after >= new).astype(int) - (before >= old).astype(int)
    pieces = {}
    for flag, label in ((1, "event"), (0, "non_event")):
        subset = change[y == flag]
        if not len(subset):
            raise ValueError("Reclassification requires both event groups")
        up = int((subset > 0).sum())
        down = int((subset < 0).sum())
        sign = 1 if flag else -1
        pieces[label] = {
            "up": up,
            "down": down,
            "contribution": sign * (up - down) / len(subset),
        }
    return {
        **pieces,
        "nri": sum(d["contribution"] for d in pieces.values()),
        "alerts_avoided": a.alerts - b.alerts,
        "false_avoided": a.fp - b.fp,
        "detections_change": b.tp - a.tp,
    }


def concordance(days: Labels, events: Labels, score: Vector) -> Report:
    validate(events, score)
    if days.shape != events.shape or not np.all(days > 0):
        raise ValueError("Invalid follow-up times")
    concordant = discordant = tied = 0
    for i in np.flatnonzero(events):
        later = (days > days[i]) | ((days == days[i]) & (events == 0))
        difference = score[i] - score[later]
        concordant += int((difference > 0).sum())
        discordant += int((difference < 0).sum())
        tied += int((difference == 0).sum())
    comparable = concordant + discordant + tied
    return {
        "value": (concordant + 0.5 * tied) / comparable if comparable else None,
        "concordant": concordant,
        "discordant": discordant,
        "tied": tied,
        "comparable": comparable,
    }


def distribution(values: Vector) -> Report:
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite measurements")
    if values.size == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None}
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "median": float(median), "q1": float(q1), "q3": float(q3)}
