import csv
from collections.abc import Iterable, Iterator
from io import StringIO
from pathlib import Path

from .measures import Report
from .storage import atomic_output, read_report


def write_rows(path: Path, rows: Iterable[Report]) -> None:
    values = list(rows)
    if not values:
        raise ValueError("Cannot export a table without observations")
    columns = list(dict.fromkeys(key for row in values for key in row))
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in values:
        if any(isinstance(value, (list, dict)) for value in row.values()):
            raise ValueError("Nested values in tabular output")
        writer.writerow(row)
    with atomic_output(path) as handle:
        handle.write(stream.getvalue().encode())


def interval_fields(key: str, estimate: Report | None) -> Report:
    item = estimate or {}
    return {
        key: item.get("value"),
        key + "_lower": item.get("lower"),
        key + "_upper": item.get("upper"),
    }


def baseline_rows(reports: dict[str, Report]) -> Iterator[Report]:
    for name, data in reports.items():
        baseline = data["baseline"]
        for variable, entry in baseline.items():
            row = {"cohort": name, "variable": variable, "patients": baseline["n"]}
            if variable == "n":
                continue
            if variable == "components":
                for component, count in entry.items():
                    yield {
                        **row,
                        "category": component,
                        "count": count,
                        "percent": 100 * count / baseline["n"],
                    }
            elif "mean" in entry:
                yield {**row, "mean": entry["mean"], "sd": entry["sd"]}
            else:
                yield {**row, "count": entry["numerator"], "percent": entry["value"]}


def model_rows(reports: dict[str, Report]) -> Iterator[Report]:
    for name, report in reports.items():
        for key, data in report["models"].items():
            cal = data.get("calibration", {})
            yield {
                "cohort": name,
                "model": key,
                **interval_fields("auroc", data["auroc"]),
                **interval_fields("wall_minus_model", data.get("wall_minus_model")),
                **interval_fields("slope", cal.get("slope")),
                **interval_fields("intercept", cal.get("intercept")),
                "in_the_large": cal.get("in_the_large"),
                "brier": cal.get("brier"),
                "ece": cal.get("ece"),
            }


def operating_rows(reports: dict[str, Report]) -> Iterator[Report]:
    for name, report in reports.items():
        for key, data in report["models"].items():
            item = data["operating"]
            row = {"cohort": name, "model": key, "threshold": data["cut"], **item["confusion"]}
            for metric, value in item.items():
                if metric != "confusion":
                    row.update(interval_fields(metric, value))
            yield row


def subgroup_rows(external: Report) -> Iterator[Report]:
    for name, data in external["audit"]["strata"].items():
        test = data["interaction"] or {}
        for i, (key, group) in enumerate(data["groups"].items()):
            yield {
                "split": name,
                "level": key,
                "n": group["n"],
                "events": group["events"],
                **interval_fields("wall", group["wall"]),
                **interval_fields("diameter", group["diameter"]),
                "interaction_p": test.get("p") if i == 0 else None,
                "degrees_of_freedom": test.get("df") if i == 0 else None,
            }


def comparison_rows(comparison: Report) -> Iterator[Report]:
    for key, row in comparison["variants"].items():
        detail = comparison["details"][key]
        probe = detail["probe"] or {}
        yield {
            "variant": key,
            **interval_fields("area", row["area"]),
            **interval_fields("difference", row["difference"]),
            "parameters": detail["parameters"],
            "add_one_gain": comparison["gains"].get(key),
            "removal_cost": comparison["costs"].get(key),
            **interval_fields("site_probe", probe.get("auroc")),
            "proxy_distance": probe.get("proxy_a_distance"),
        }


def monthly_rows(history: Report) -> Iterator[Report]:
    for month in history["drift"]["months"]:
        yield {
            "month": month["month"],
            "scored": month["n"],
            "mean_probability": month.get("mean"),
            "alert_fraction": month.get("alert_rate"),
            "total_variation": month.get("tv"),
            **interval_fields("slope", month.get("slope")),
            "trigger": month.get("trigger"),
        }


def workflow_rows(history: Report) -> Iterator[Report]:
    screen = history["screen"]
    workload = history["workload"]
    safety = history["safety"]
    denominators = {
        "unscored": screen["patients"] - screen["availability"]["numerator"],
        "roles": workload["reviewed_24h"]["denominator"],
        "actions": workload["action_7d"]["numerator"],
        "missed_components": safety["operating"]["confusion"]["fn"],
        "missed_by_diameter": safety["operating"]["confusion"]["fn"],
    }
    sections = {
        "coverage": screen,
        "workflow": workload,
        "safety": safety,
    }
    for heading, section in sections.items():
        for label, entry in section.items():
            row = {"section": heading, "metric": label}
            if label in denominators:
                for name, value in entry.items():
                    yield {
                        **row,
                        "category": name,
                        "count": value,
                        "denominator": denominators[label],
                    }
            elif label == "by_site":
                for key, item in entry.items():
                    yield {**row, "category": key, **item}
            elif isinstance(entry, int):
                yield {**row, "count": entry}
            elif label != "operating":
                yield {**row, **entry}


def diagnostic_rows(data: Report) -> Iterator[Report]:
    for key in ("primary", "competing_censored"):
        row = data["time"][key]
        yield {
            "endpoint": key,
            "c_index": row["value"],
            "pairs": row["comparable"],
            "ties": row["tied"],
            "discordant": row["discordant"],
        }
    yield {
        "endpoint": "rupture_or_new_sign",
        **interval_fields("area", data["restricted_auc"]),
        "events": data["restricted_events"],
    }


def curve_rows(models: Report, analysis: str) -> Iterator[Report]:
    for key, entry in models.items():
        if analysis == "calibration":
            if "calibration" not in entry:
                continue
            data = entry["calibration"]["bins"]
        else:
            data = entry["decision"]
        for position, item in enumerate(data, 1):
            yield {"model": key, "point": position, **item}


def tables(root: Path, output: Path) -> None:
    main = root / "triphasic"
    sources = {key: read_report(main / f"{key}.json") for key in ("development", "external")}
    prospective = main / "prospective.json"
    if prospective.exists():
        sources["prospective"] = read_report(prospective)
    write_rows(output / "baseline.csv", baseline_rows(sources))
    write_rows(output / "discrimination.csv", model_rows(sources))
    write_rows(output / "operating.csv", operating_rows(sources))
    external = sources["external"]
    write_rows(output / "subgroups.csv", subgroup_rows(external))
    write_rows(output / "sensitivity.csv", diagnostic_rows(external["audit"]))
    for key in ("calibration", "decision"):
        write_rows(output / f"external_{key}.csv", curve_rows(external["models"], key))
    history = sources.get("prospective", {}).get("history")
    if history is not None:
        write_rows(output / "workflow.csv", workflow_rows(history))
        write_rows(output / "months.csv", monthly_rows(history))
    comparisons = root / "comparisons.json"
    if comparisons.exists():
        write_rows(output / "variants.csv", comparison_rows(read_report(comparisons)))
