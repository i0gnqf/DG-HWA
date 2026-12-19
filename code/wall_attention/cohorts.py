from collections import Counter
from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import calibrate, decision_curve, interaction, log_odds
from .measures import (
    Labels,
    Report,
    Vector,
    auc,
    concordance,
    discrimination,
    fraction,
    operating,
    paired,
    reclassification,
    validate,
)
from .settings import Analysis
from .volumes import CLINICAL, Participant, Patient, Split


def outcomes(cases: Sequence[Patient]) -> Labels:
    return np.array([c.event for c in cases], dtype=np.int64)


def clinical_matrix(cases: Sequence[Participant]) -> Vector:
    return np.array([c.clinical for c in cases], dtype=np.float64)


def baseline(cases: Sequence[Participant]) -> Report:
    if not cases:
        raise ValueError("No examinations")
    x = clinical_matrix(cases)
    n = len(cases)
    result: Report = {"n": n, "components": dict(Counter(c.component for c in cases))}
    for column, key in enumerate(CLINICAL):
        vector = x[:, column]
        if key in ("age", "diameter"):
            result[key] = {
                "mean": float(vector.mean()),
                "sd": float(vector.std(ddof=1)) if n > 1 else None,
            }
        elif key == "egfr":
            result["egfr_below_60"] = fraction(int((vector < 60).sum()), n, 100)
        else:
            result[key] = fraction(int(vector.sum()), n, 100)
    bands = np.digitize(x[:, -1], [50, 55])
    for group, label in enumerate(("under_50", "50_to_under_55", "at_least_55")):
        result[label] = fraction(int((bands == group).sum()), n, 100)
    result["thrombus"] = fraction(sum(c.thrombus for c in cases), n, 100)
    result["statin"] = fraction(sum(c.statin for c in cases), n, 100)
    result["event"] = fraction(sum(c.event for c in cases), n, 100)
    return result


def regression(train: Vector, y: Labels, test: Vector) -> Vector:
    model = make_pipeline(
        StandardScaler(), LogisticRegression(solver="newton-cg", penalty=None, max_iter=2000)
    )
    model.fit(train, y)
    return np.asarray(model.predict_proba(test)[:, 1], dtype=np.float64)


def comparators(
    development: Sequence[Patient],
    held: Sequence[Patient],
    development_score: Vector,
    held_score: Vector,
    splits: Sequence[Split] | None = None,
) -> dict[str, Vector]:
    train, test = clinical_matrix(development), clinical_matrix(held)
    y = outcomes(development)
    validate(y, development_score, True)
    validate(outcomes(held), held_score, True)
    scores = {"diameter": test[:, -1], "wall": held_score}
    if splits is not None:
        if list(development) != list(held):
            raise ValueError("Out-of-fold covariates must be in original order")
        column = np.zeros(len(y), dtype=int)
        for fold in splits:
            if set(fold.development) & set(fold.held):
                raise ValueError("Fold overlap")
            column[fold.held] += 1
        if np.any(column != 1):
            raise ValueError("Incomplete or overlapping out-of-fold assignments")
        result = np.empty(len(held))
        for fit, held_indices in splits:
            result[held_indices] = regression(train[fit], y[fit], test[held_indices])
        scores["clinical"] = result
    else:
        scores["clinical"] = regression(train, y, test)
    return scores


def incremental_value(
    development: Sequence[Patient],
    held: Sequence[Patient],
    oof: Vector,
    scores: dict[str, Vector],
    replicates: int,
    seed: int,
) -> Report:
    train = np.column_stack((clinical_matrix(development), log_odds(oof)))
    test = np.column_stack((clinical_matrix(held), log_odds(scores["wall"])))
    combined = regression(train, outcomes(development), test)
    y = outcomes(held)
    return {
        "combined_auroc": discrimination(y, combined).record(),
        "gain_over_clinical": paired(
            y, combined, scores["clinical"], replicates, seed
        ).record(),
        "gain_over_wall": paired(y, combined, scores["wall"], replicates, seed).record(),
    }


def subgroup_masks(cases: Sequence[Patient]) -> dict[str, tuple[Labels, tuple[str, ...]]]:
    matrix = clinical_matrix(cases)
    return {
        "sex": (matrix[:, 1].astype(np.int64), ("women", "men")),
        "size": (
            np.digitize(matrix[:, -1], [50.0, 55.0]),
            ("under_50", "50_to_under_55", "at_least_55"),
        ),
        "thrombus": (np.asarray([c.thrombus for c in cases]), ("absent", "present")),
        "age": ((matrix[:, 0] >= 70).astype(np.int64), ("under_70", "at_least_70")),
        "egfr": ((matrix[:, 6] >= 60).astype(np.int64), ("below_60", "at_least_60")),
    }


def subgroups(cases: Sequence[Patient], probability: Vector) -> Report:
    y = outcomes(cases)
    diameter = clinical_matrix(cases)[:, -1]
    table = {}
    for split, (group, levels) in subgroup_masks(cases).items():
        rows: Report = {}
        for label, name in enumerate(levels):
            use = group == label
            n = int(use.sum())
            events = int(y[use].sum())
            data: Report = {"n": n, "events": events, "wall": None, "diameter": None}
            if 0 < events < n:
                data["wall"] = discrimination(y[use], probability[use]).record()
                data["diameter"] = discrimination(y[use], diameter[use]).record()
            rows[name] = data
        test = (
            interaction(y, probability, group) if len(np.unique(group)) == len(levels) else None
        )
        table[split] = {"groups": rows, "interaction": test}
    return table


def time_analysis(cases: Sequence[Patient], score: Vector) -> Report:
    y = outcomes(cases)
    days = np.array([case.days for case in cases])
    compete = np.array([case.competition or 367 for case in cases])
    observed = (y * (days <= compete)).astype(np.int64)
    return {
        "primary": concordance(days, y, score),
        "competing_censored": concordance(np.minimum(days, compete), observed, score),
        "early_censor_count": int((compete < days).sum()),
    }


def external_audit(cases: Sequence[Patient], probability: Vector, bins: int) -> Report:
    if any(c.cohort != "external" or c.site != "B" for c in cases):
        raise ValueError("External analysis is reserved for Site B")
    y = outcomes(cases)
    diameter = clinical_matrix(cases)[:, -1]
    restricted = np.asarray([c.component in ("rupture", "sign") for c in cases], dtype=np.int64)
    area = auc(y, probability)
    gain = area - auc(y, diameter)
    calibration = calibrate(y, probability, bins)
    slope = calibration["slope"]
    return {
        "primary_success": (
            area >= 0.80 and 0.85 <= slope["value"] <= 1.15 if slope is not None else None
        ),
        "gain_vs_diameter": gain,
        "mcid_met": gain >= 0.05,
        "restricted_events": int(restricted.sum()),
        "restricted_auc": (
            discrimination(restricted, probability).record()
            if 0 < restricted.sum() < len(y)
            else None
        ),
        "time": time_analysis(cases, probability),
        "strata": subgroups(cases, probability),
    }


def cohort_report(
    cases: Sequence[Patient],
    scores: dict[str, Vector],
    thresholds: dict[str, float],
    analysis: Analysis,
    seed: int,
) -> Report:
    y = outcomes(cases)
    models: Report = {}
    for name, values in scores.items():
        estimate = discrimination(y, values)
        summary: Report = {
            "auroc": estimate.record(),
            "cut": thresholds[name],
            "operating": operating(y, values, thresholds[name]).metrics(),
            "decision": decision_curve(estimate.value, float(y.mean())),
        }
        if name != "diameter":
            summary["calibration"] = calibrate(y, values, analysis.bins)
        if name != "wall":
            difference = paired(y, scores["wall"], values, analysis.replicates, seed)
            summary["wall_minus_model"] = difference.record()
        models[name] = summary
    change = reclassification(
        y, scores["diameter"], scores["wall"], thresholds["diameter"], thresholds["wall"]
    )
    return {
        "baseline": baseline(cases),
        "models": models,
        "reclassification": change,
        "time": time_analysis(cases, scores["wall"]),
    }
