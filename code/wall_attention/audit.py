from dataclasses import dataclass, field
from math import isclose
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

from .measures import Labels, Report, Vector
from .storage import digest, read_report, save_report, signature


@dataclass
class Reconciliation:
    comparisons: int = 0
    differences: list[str] = field(default_factory=list)

    def equal(self, name: str, observed: object, expected: object) -> None:
        self.comparisons += 1
        if isinstance(observed, (float, np.floating)) and isinstance(
            expected, (float, int, np.number)
        ):
            ok = isclose(float(observed), float(expected), rel_tol=1e-8, abs_tol=1e-9)
        else:
            ok = observed == expected
        if not ok:
            self.differences.append(name)

    def result(self) -> Report:
        return {
            "status": "FAIL" if self.differences else "PASS",
            "comparisons": self.comparisons,
            "discrepancies": self.differences,
        }


def check_counts(
    audit: Reconciliation, name: str, counts: Report, y: Labels, calls: Labels
) -> None:
    tn, fp, fn, tp = confusion_matrix(y, calls, labels=[0, 1]).ravel().tolist()
    expected = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    audit.equal(name + ".counts", counts["confusion"], expected)
    proportions = {
        "sensitivity": (tp, int(np.sum(y)), 1),
        "specificity": (tn, int(np.sum(y == 0)), 1),
        "ppv": (tp, int(np.sum(calls)), 1),
        "npv": (tn, int(np.sum(calls == 0)), 1),
        "alert_percent": (tp + fp, len(y), 100),
        "false_per_100": (fp, len(y), 100),
    }
    for key, (success, total, factor) in proportions.items():
        item = counts[key]
        audit.equal(name + "." + key + ".numerator", item["numerator"], success)
        audit.equal(name + "." + key + ".denominator", item["denominator"], total)
        expected_value = factor * success / total if total else None
        audit.equal(name + "." + key, item["value"], expected_value)
        if total:
            audit.equal(
                name + "." + key + ".interval",
                item["lower"] - 1e-10 <= item["value"] <= item["upper"] + 1e-10,
                True,
            )


def check_risk(
    audit: Reconciliation, name: str, stats: Report, y: Labels, risks: Vector
) -> None:
    audit.equal(name + ".brier", stats["brier"], brier_score_loss(y, risks))
    ordered = sorted(zip(risks.tolist(), y.tolist(), strict=True), key=lambda pair: pair[0])
    start = 0
    deviations = []
    sizes = []
    for i, row in enumerate(stats["bins"]):
        n = row["n"]
        sizes.append(n)
        members = ordered[start : start + n]
        predicted = sum(point[0] for point in members)
        observed = sum(point[1] for point in members)
        audit.equal(f"{name}.bin{i}.expected", row["predicted"], predicted / n)
        audit.equal(f"{name}.bin{i}.observed", row["observed"], observed / n)
        deviations.append(abs(predicted - observed))
        start += n
    audit.equal(name + ".bin_total", start, len(y))
    audit.equal(name + ".frequency_spread", max(sizes) - min(sizes) <= 1, True)
    audit.equal(name + ".ece", stats["ece"], sum(deviations) / len(y))
    if stats["slope"] is not None:
        x = np.clip(risks, 1e-7, 1 - 1e-7)
        logits = np.log(x / (1 - x))
        eta = stats["intercept"]["value"] + stats["slope"]["value"] * logits
        residual = 1 / (1 + np.exp(-np.clip(eta, -60, 60))) - y
        audit.equal(name + ".intercept_equation", abs(residual.sum()) < 1e-3, True)
        audit.equal(name + ".slope_equation", abs((residual * logits).sum()) < 1e-3, True)


def check_decisions(
    audit: Reconciliation, name: str, rows: list[Report], prevalence: float
) -> None:
    audit.equal(name + ".from", rows[0]["threshold"], 0.05)
    audit.equal(name + ".to", rows[-1]["threshold"], 0.40)
    pre = 0.0
    for i, row in enumerate(rows):
        x = row["threshold"]
        odds = x / (1 - x)
        audit.equal(f"{name}.order{i}", x > pre, True)
        pre = x
        audit.equal(f"{name}.all{i}", row["all"], (prevalence - x) / (1 - x))
        positive = row["true_positive_rate"] * prevalence
        false = row["false_positive_rate"] * (1 - prevalence)
        audit.equal(f"{name}.model{i}", row["model"], positive - odds * false)


def check_split(audit: Reconciliation, name: str, groups: Report, n: int, events: int) -> None:
    for key, split in groups.items():
        rows = split["groups"].values()
        audit.equal(f"{name}.{key}.members", sum(item["n"] for item in rows), n)
        audit.equal(f"{name}.{key}.outcomes", sum(item["events"] for item in rows), events)


def check_cohort(
    directory: Path,
    name: str,
    locked: Report,
    sensitivity: float,
    audit: Reconciliation,
) -> None:
    result = read_report(directory / f"{name}.json")
    path = directory / f"{name}_paired.npz"
    audit.equal(name + ".paired", digest(path), result["paired_sha256"])
    audit.equal(name + ".frozen", signature(locked), result["lock_sha256"])
    with np.load(path, allow_pickle=False) as rows:
        y = rows["labels"]
        base = result["baseline"]
        audit.equal(name + ".n", base["n"], len(y))
        audit.equal(name + ".event", base["event"]["numerator"], int(y.sum()))
        if name == "external":
            check_split(audit, name, result["audit"]["strata"], len(y), int(y.sum()))
        if name == "development":
            audit.equal(name + ".oof", rows["wall"].tolist(), locked["oof"])
        for key, model in result["models"].items():
            score = rows[key]
            prefix = name + "." + key
            estimated = roc_auc_score(y, score)
            audit.equal(prefix + ".auc", model["auroc"]["value"], estimated)
            audit.equal(prefix + ".cut", model["cut"], locked["thresholds"][key])
            threshold = model["cut"]
            calls = (score >= threshold).astype(np.int64)
            if name == "development":
                positive = score[y == 1]
                audit.equal(
                    prefix + ".target",
                    float(np.mean(positive >= threshold)) >= sensitivity,
                    True,
                )
                audit.equal(
                    prefix + ".max_cut",
                    float(np.mean(positive > threshold)) < sensitivity,
                    True,
                )
            check_counts(audit, prefix, model["operating"], y, calls)
            check_decisions(audit, prefix, model["decision"], float(y.mean()))
            if "calibration" in model:
                check_risk(audit, prefix, model["calibration"], y, score)
        if "history" in result:
            history = result["history"]
            reference = result["models"]["wall"]["operating"]["confusion"]
            audit.equal(
                name + ".safety", history["safety"]["operating"]["confusion"], reference
            )
            monthly = sum(record["n"] for record in history["drift"]["months"])
            audit.equal(name + ".months", monthly, len(y))
            missed = sum(history["safety"]["missed_components"].values())
            audit.equal(name + ".missed", missed, reference["fn"])


def reconcile(directory: Path) -> Report:
    evidence = Reconciliation()
    protocol = directory / "protocol.json"
    plan = read_report(protocol)["plan"]
    locked = read_report(directory / "locked.json")
    evidence.equal("protocol", locked["protocol_sha256"], digest(protocol))
    sensitivity = plan["analysis"]["sensitivity"]
    for key in ("development", "external", "prospective"):
        if key == "prospective" and not (directory / "prospective.json").exists():
            continue
        check_cohort(directory, key, locked, sensitivity, evidence)
    result = evidence.result()
    save_report(directory / "reconciliation.json", result)
    return result
