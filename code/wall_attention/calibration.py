from math import sqrt

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, ndtr, ndtri
from scipy.stats import chi2

from .measures import Labels, Report, Vector, Z, validate


def log_odds(probability: Vector) -> Vector:
    return np.asarray(logit(np.clip(probability, 1e-7, 1 - 1e-7)), dtype=np.float64)


def logistic_fit(design: Vector, y: Labels) -> tuple[Vector, float, Vector] | None:
    if design.ndim != 2 or design.shape[0] != len(y) or not np.isfinite(design).all():
        raise ValueError("Invalid design matrix")
    if len(np.unique(y)) < 2 or np.linalg.matrix_rank(design) < design.shape[1]:
        return None

    def criterion(coef: Vector) -> tuple[float, Vector]:
        linear = np.einsum("ij,j->i", design, coef)
        loss = np.logaddexp(0, linear) - y * linear
        gradient = np.einsum("ij,i->j", design, expit(linear) - y)
        return float(loss.sum()), gradient

    fit = minimize(criterion, np.zeros(design.shape[1]), method="BFGS", jac=True)
    if not fit.success and np.linalg.norm(fit.jac) > 1e-4:
        return None
    risk = expit(np.einsum("ij,j->i", design, fit.x))
    information = np.einsum("ij,i,ik->jk", design, risk * (1 - risk), design)
    if np.linalg.cond(information) > 1e10 or np.any(np.abs(fit.x) > 50):
        return None
    variances = np.diag(np.linalg.inv(information))
    if (variances < 0).any() or variances.max() > 1e6:
        return None
    return fit.x, float(fit.fun), np.sqrt(variances)


def reliability(y: Labels, probability: Vector, bins: int) -> list[Report]:
    validate(y, probability, True)
    if bins < 1:
        raise ValueError("At least one calibration bin is required")
    ranking = np.argsort(probability, kind="stable")
    results = []
    for indices in np.array_split(ranking, min(bins, len(y))):
        observed = float(y[indices].mean())
        expected = float(probability[indices].mean())
        results.append(
            {
                "n": len(indices),
                "predicted": expected,
                "observed": observed,
                "minimum": float(probability[indices].min()),
                "maximum": float(probability[indices].max()),
                "weighted_error": len(indices) * abs(observed - expected) / len(y),
            }
        )
    return results


def calibrate(y: Labels, probability: Vector, bins: int = 10) -> Report:
    cells = reliability(y, probability, bins)
    logits = log_odds(probability)
    design = np.column_stack((np.ones(len(y)), logits))
    fit = logistic_fit(design, y)
    offset = None
    if 0 < y.sum() < len(y):
        offset = float(
            brentq(lambda shift: float(expit(logits + shift).mean() - y.mean()), -60, 60)
        )
    results: Report = {
        "brier": float(np.mean((y - probability) ** 2)),
        "ece": sum(row["weighted_error"] for row in cells),
        "bins": cells,
        "slope": None,
        "intercept": None,
        "in_the_large": offset,
    }
    if fit is not None:
        coefficient, _, se = fit
        for i, parameter in enumerate(("intercept", "slope")):
            a = float(coefficient[i])
            margin = float(Z * se[i])
            results[parameter] = {"value": a, "lower": a - margin, "upper": a + margin}
    return results


def interaction(y: Labels, probability: Vector, groups: Labels) -> Report:
    validate(y, probability, True)
    if groups.shape != y.shape:
        raise ValueError("Missing subgroup assignments")
    levels = np.unique(groups)
    covariate = log_odds(probability)
    indicators = (groups[:, None] == levels[1:]).astype(float)
    main = np.column_stack((np.ones(len(y)), covariate, indicators))
    extended = np.column_stack((main, indicators * covariate[:, None]))
    null = logistic_fit(main, y)
    full = logistic_fit(extended, y)
    df = len(levels) - 1
    if not df or null is None or full is None:
        return {"df": df, "lr": None, "p": None}
    test = max(0.0, 2 * (null[1] - full[1]))
    return {"df": df, "lr": test, "p": float(chi2.sf(test, df))}


def separation(area: float) -> float:
    if not 0 <= area <= 1:
        raise ValueError("Invalid AUROC")
    return float(sqrt(2) * ndtri(np.clip(area, 1e-10, 1 - 1e-10)))


def binormal_roc(area: float, resolution: int = 201) -> tuple[Vector, Vector]:
    if resolution < 3:
        raise ValueError("ROC grid too short")
    false_positive = np.linspace(0.0, 1.0, resolution)
    true_positive = ndtr(ndtri(false_positive) + separation(area))
    return false_positive, true_positive


def decision_curve(area: float, prevalence: float) -> list[Report]:
    if not 0 < prevalence < 1:
        raise ValueError("A nondegenerate prevalence is required")
    distance = abs(separation(area))
    rows = []
    for threshold in np.linspace(0.05, 0.4, 71):
        odds = float(threshold / (1 - threshold))
        all_benefit = prevalence - (1 - prevalence) * odds
        if distance < 1e-10:
            tpr = fpr = float(prevalence >= threshold)
        else:
            boundary = (logit(threshold) - logit(prevalence)) / distance + distance / 2
            tpr = float(ndtr(distance - boundary))
            fpr = float(ndtr(-boundary))
        benefit = prevalence * tpr - (1 - prevalence) * odds * fpr
        rows.append(
            {
                "threshold": float(threshold),
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "model": benefit,
                "all": all_benefit,
                "none": 0.0,
            }
        )
    return rows
