from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .measures import (
    Labels,
    Report,
    Vector,
    auc,
    bootstrap_indices,
    discrimination,
    paired,
    percentile,
    validate,
)

ADD = ("centre_only", "style_only", "consistency_only")
REMOVE = ("without_centre", "without_style", "without_consistency")


def contrast(y: Labels, variants: dict[str, Vector], repeats: int, seed: int) -> Report:
    required = {"triphasic", "no_dg", *ADD, *REMOVE}
    if required - variants.keys():
        raise ValueError("The full three-component factorial study is incomplete")
    full = variants["triphasic"]
    scores = {key: auc(y, value) for key, value in variants.items()}
    rows: Report = {}
    for name, probabilities in variants.items():
        summary = discrimination(y, probabilities)
        rows[name] = {
            "area": summary.record(),
            "difference": paired(y, probabilities, full, repeats, seed).record(),
        }
    gains = {k: scores[k] - scores["no_dg"] for k in ADD}
    costs = {k: scores["triphasic"] - scores[k] for k in REMOVE}
    joint = scores["triphasic"] - scores["no_dg"]
    return {
        "variants": rows,
        "gains": gains,
        "costs": costs,
        "joint": joint,
        "sum": sum(gains.values()),
        "interaction": joint - sum(gains.values()),
    }


def probe(a: Vector, b: Vector, folds: int, seed: int) -> Report:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Penultimate representations are incompatible")
    if min(len(a), len(b)) < folds:
        raise ValueError("Too few site examples for the requested probe")
    features = np.vstack((a, b))
    sites = np.repeat([0, 1], [len(a), len(b)])
    held = np.empty(len(sites))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(features, sites):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000),
        )
        model.fit(features[train], sites[train])
        held[test] = model.predict_proba(features[test])[:, 1]
    error = 1 - float(balanced_accuracy_score(sites, held >= 0.5))
    estimate = discrimination(sites, held)
    return {
        "auroc": estimate.record(),
        "balanced_error": error,
        "proxy_a_distance": 2 * (1 - 2 * min(error, 1 - error)),
        "auc_contrast": 4 * abs(estimate.value - 0.5),
    }


def readers(
    y: Labels,
    model: Vector,
    unassisted: Vector,
    team: Vector,
    repeats: int,
    seed: int,
) -> Report:
    validate(y, model, True)
    if unassisted.shape != team.shape or team.ndim != 2 or team.shape[1] != len(y):
        raise ValueError("Expected paired reader by examination matrices")
    if team.shape[0] == 0 or not np.isfinite(team).all() or not np.isfinite(unassisted).all():
        raise ValueError("Incomplete reader data")
    arms = {"clinician": unassisted.mean(0), "model": model, "team": team.mean(0)}
    values = {key: discrimination(y, score) for key, score in arms.items()}

    def gain(index: Labels) -> float:
        areas = {key: auc(y[index], score[index]) for key, score in arms.items()}
        return areas["team"] - max(areas["model"], areas["clinician"])

    observed = gain(np.arange(len(y)))
    samples = [gain(i) for i in bootstrap_indices(y, repeats, seed)]
    left = sum(v <= 0 for v in samples)
    right = sum(v >= 0 for v in samples)
    return {
        "readers": len(team),
        "exams": len(y),
        "events": int(y.sum()),
        "arms": {name: result.record() for name, result in values.items()},
        "team_gain": percentile(observed, samples).record(),
        "two_sided_tail": min(1.0, 2 * (min(left, right) + 1) / (repeats + 1)),
    }


def ensemble_uncertainty(y: Labels, probabilities: Sequence[Vector]) -> Report:
    if not probabilities:
        raise ValueError("No seed runs")
    for row in probabilities:
        validate(y, row, True)
    matrix = np.stack(probabilities)
    average = matrix.mean(0)
    between = np.var(matrix, axis=0)
    within = np.mean(matrix * (1 - matrix), axis=0)
    return {
        "runs": len(matrix),
        "individual_auc": [auc(y, row) for row in matrix],
        "pooled_auc": auc(y, average),
        "mean_between_variance": float(between.mean()),
        "mean_within_variance": float(within.mean()),
    }


def weighted_sets(
    development_y: Labels,
    development_score: Vector,
    validation_y: Labels,
    validation_score: Vector,
    reference_weight: Vector,
    held_weight: Vector,
    alpha: float = 0.1,
) -> Report:
    validate(development_y, development_score, True)
    validate(validation_y, validation_score, True)
    if not 0 < alpha < 1:
        raise ValueError("Invalid miscoverage")
    for weight, labels in ((reference_weight, development_y), (held_weight, validation_y)):
        if weight.shape != labels.shape or np.any(weight <= 0) or not np.isfinite(weight).all():
            raise ValueError("Expected positive importance ratios")
    errors = np.abs(development_y - development_score)
    order = np.argsort(errors)
    cumulative = np.cumsum(reference_weight[order])
    quantile = (1 - alpha) * (cumulative[-1] + held_weight)
    position = np.searchsorted(cumulative, quantile)
    support = np.append(errors[order], np.inf)
    widths = support[position]
    accepted = np.column_stack((validation_score, 1 - validation_score)) <= widths[:, None]
    membership = accepted[np.arange(len(validation_y)), validation_y]
    size = accepted.sum(axis=1)
    return {
        "nominal": 1 - alpha,
        "coverage": float(membership.mean()),
        "mean_size": float(size.mean()),
        "ambiguous": int((size == 2).sum()),
        "empty": int((size == 0).sum()),
    }
