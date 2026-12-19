from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .calibration import binormal_roc
from .measures import Report
from .storage import read_report

NAVY = "#143758"
TEAL = "#007e79"
ORANGE = "#c05221"
GRAY = "#657483"
GOLD = "#ae8114"
DISPLAY = {"wall": "DG-HWA", "clinical": "Clinical", "diameter": "Diameter"}
COLORS = {"wall": TEAL, "clinical": NAVY, "diameter": ORANGE}
LABELS = {
    "triphasic": "DG-HWA",
    "native": "Non-contrast",
    "arterial": "Arterial",
    "paired": "Arterial and delayed",
    "global_volume": "Global transformer",
    "slice_hierarchy": "Slice attention",
    "resnet50": "3D ResNet-50",
    "radiomics": "Boosted trees",
}


def panels(title: str, height: float = 9) -> tuple[Figure, list[Axes]]:
    fig = Figure(figsize=(14, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=16, weight="bold", color=NAVY)
    axes = list(fig.subplots(2, 2).flat)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRAY)
        ax.tick_params(labelsize=9, colors=NAVY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.55, color="#dce5ea")
    return fig, axes


def caption(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, pad=10, color=NAVY, weight="bold")
    ax.set_xlabel(xlabel, color=NAVY)
    ax.set_ylabel(ylabel, color=NAVY)


def interval(ax: Axes, row: Report, y: float, color: str, label: str | None = None) -> None:
    x = row["value"]
    lower, upper = row["lower"], row["upper"]
    ax.errorbar(
        x,
        y,
        xerr=[[max(x - lower, 0)], [max(upper - x, 0)]],
        color=color,
        capsize=2,
        fmt="o",
        markersize=5,
        label=label,
    )


def draw_primary(root: Path, output: Path) -> None:
    directory = root / "triphasic"
    original = read_report(directory / "development.json")["models"]
    external = read_report(directory / "external.json")["models"]
    series = [("Development", original), ("External", external)]
    prospective = directory / "prospective.json"
    if prospective.exists():
        series.append(("Prospective", read_report(prospective)["models"]))
    fig, (roc, reliability, utility, burden) = panels(
        "Discrimination, calibration and alert burden"
    )
    caption(roc, "a   Binormal ROC curves", "False-positive rate", "True-positive rate")
    roc.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1)
    curves = [
        (name, models["wall"], color)
        for (name, models), color in zip(series, [NAVY, TEAL, GOLD])
    ]
    curves.extend(
        [
            ("External clinical", external["clinical"], GRAY),
            ("External diameter", external["diameter"], ORANGE),
        ]
    )
    for label, summary, color in curves:
        area = summary["auroc"]["value"]
        x, y = binormal_roc(area)
        roc.plot(x, y, label=f"{label}  {area:.3f}", color=color, linewidth=1.9)
    roc.legend(loc="lower right", fontsize=8, frameon=False)
    caption(
        reliability, "b   Equal-frequency groups", "Mean predicted risk", "Observed proportion"
    )
    reliability.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1)
    cells = [(name, model["wall"]["calibration"]) for name, model in series[1:]]
    baseline = root / "no_dg" / "external.json"
    if baseline.is_file():
        cells.append(
            ("No domain objectives", read_report(baseline)["models"]["wall"]["calibration"])
        )
    for (name, cal), color in zip(cells, [TEAL, NAVY, ORANGE]):
        bins = cal["bins"]
        reliability.plot(
            [row["predicted"] for row in bins],
            [row["observed"] for row in bins],
            marker="o",
            markersize=4,
            label=name,
            color=color,
        )
    reliability.legend(frameon=False, fontsize=9)
    caption(utility, "c   External decision curves", "Risk threshold", "Net benefit")
    for key, label in DISPLAY.items():
        data = external[key]["decision"]
        x = np.asarray([row["threshold"] for row in data])
        utility.plot(x, [row["model"] for row in data], label=label, color=COLORS[key])
    utility.plot(x, [row["all"] for row in data], "--", label="Alert all", color=GRAY)
    utility.axhline(0, color=GRAY, linewidth=1)
    utility.xaxis.set_major_formatter(PercentFormatter(1))
    utility.legend(frameon=False, fontsize=9)
    caption(burden, "d   Frozen operating points", "", "False alerts per 100")
    locations = np.arange(len(series))
    for offset, key in enumerate(DISPLAY):
        heights = [models[key]["operating"]["false_per_100"]["value"] for _, models in series]
        bars = burden.bar(
            locations + (offset - 1) * 0.24,
            heights,
            0.22,
            color=COLORS[key],
            label=DISPLAY[key],
        )
        burden.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    burden.set_xticks(locations, [name for name, _ in series])
    burden.margins(y=0.25)
    burden.legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(output, dpi=180)


def draw_variants(root: Path, output: Path) -> None:
    study = read_report(root / "comparisons.json")
    external = read_report(root / "triphasic" / "external.json")
    fig, (models, probe, strata, gains) = panels("Transfer across centres", 11)
    caption(models, "a   Architecture and phase comparisons", "External AUROC", "")
    names = [key for key in LABELS if key in study["variants"]]
    for i, key in enumerate(names):
        summary = study["variants"][key]["area"]
        interval(models, summary, i, TEAL if key == "triphasic" else NAVY)
    models.set_yticks(range(len(names)), [LABELS[k] for k in names])
    models.invert_yaxis()
    caption(probe, "b   Logistic centre probe", "Site AUROC", "")
    for i, key in enumerate(("no_dg", "triphasic")):
        result = study["details"][key]["probe"]
        if result is None:
            raise ValueError("Both centre probes required")
        interval(probe, result["auroc"], i, [ORANGE, TEAL][i])
        probe.text(
            0.03, i + 0.22, f"Proxy A-distance  {result['proxy_a_distance']:.3f}", color=NAVY
        )
    probe.set_ylim(-0.5, 1.6)
    probe.set_xlim(0, 1)
    probe.axvline(0.5, linestyle="--", color=GRAY)
    probe.set_yticks([0, 1], ["No domain objectives", "DG-HWA"])
    caption(strata, "c   External subgroups", "AUROC and 95% CI", "")
    labels: list[str] = []
    represented: set[str] = set()
    for name, data in external["audit"]["strata"].items():
        for level, row in data["groups"].items():
            pos = len(labels)
            labels.append(f"{name}   {level}".replace("_", " "))
            for key, offset in (("wall", -0.12), ("diameter", 0.12)):
                if row[key] is not None:
                    interval(
                        strata,
                        row[key],
                        pos + offset,
                        COLORS[key],
                        DISPLAY[key] if key not in represented else None,
                    )
                    represented.add(key)
    strata.set_yticks(range(len(labels)), labels)
    strata.invert_yaxis()
    if represented:
        strata.legend(loc="best", frameon=False, fontsize=8)
    caption(gains, "d   Complementarity", "", "Change in external AUROC")
    points = np.arange(3)
    components = ("centre", "style", "consistency")
    additions = [study["gains"][k + "_only"] for k in components]
    omissions = [-study["costs"]["without_" + k] for k in components]
    gains.bar(points - 0.16, additions, 0.3, color=TEAL, label="Add one")
    gains.bar(points + 0.16, omissions, 0.3, color=ORANGE, label="Remove one")
    gains.axhline(0, linewidth=1, color=GRAY)
    gains.axhline(study["joint"], color=NAVY, linestyle="--", label="Joint gain")
    gains.set_xticks(points, ["Centre", "Style", "Consistency"])
    gains.margins(y=0.25)
    gains.legend(ncol=3, frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)


def draw_history(root: Path, output: Path) -> None:
    report = read_report(root / "triphasic" / "prospective.json")["history"]
    drift = report["drift"]
    workload = report["workload"]
    safety = report["safety"]
    fig, (trend, timing, cascade, missed) = panels("Historical prospective cohort")
    caption(trend, "a   Monthly surveillance", "Month", "Alert rate")
    series = drift["months"]
    months = [row["month"] for row in series]
    trend.plot(
        months, [r.get("alert_rate") for r in series], color=ORANGE, marker="o", markersize=4
    )
    trend.yaxis.set_major_formatter(PercentFormatter(1))
    trend.tick_params(axis="y", colors=ORANGE)
    secondary = trend.twinx()
    secondary.plot(months, [r.get("mean") for r in series], color=NAVY)
    secondary.axhline(drift["reference_mean"], color=NAVY, linestyle="--", linewidth=1)
    secondary.set_ylabel("Mean risk and development reference", color=NAVY)
    caption(timing, "b   Median and interquartile range", "Minutes", "")
    measurements = [("cta_minutes", 1), ("review_minutes", 1), ("action_days", 1440)]
    for i, (key, scale) in enumerate(measurements):
        item = workload[key]
        if item["n"]:
            timing.hlines(i, item["q1"] * scale, item["q3"] * scale, color=NAVY, linewidth=3)
            timing.scatter(
                item["median"] * scale, i, facecolors="white", edgecolors=TEAL, zorder=3
            )
    timing.set_xscale("symlog", linthresh=1)
    timing.set_yticks([0, 1, 2], ["CTA to score", "Score to review", "Alert to action"])
    timing.set_ylim(-0.6, 2.6)
    caption(cascade, "c   Locked operating point", "Outcome", "Score")
    cells = safety["operating"]["confusion"]
    matrix = np.array([[cells["tp"], cells["fp"]], [cells["fn"], cells["tn"]]])
    cascade.grid(False)
    cascade.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    cascade.set_xticks([0, 1], ["Event", "No event"])
    cascade.set_yticks([0, 1], ["Above or equal", "Below"])
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() / 2 else NAVY
        cascade.text(
            column, row, str(value), ha="center", va="center", color=color, fontsize=16
        )
    caption(missed, "d   Missed events", "Patients", "")
    reasons = ("expansion", "sign", "rupture")
    values = [safety["missed_components"].get(label, 0) for label in reasons]
    bars = missed.barh(["Rapid expansion", "New CTA sign", "Rupture"], values, color=ORANGE)
    missed.bar_label(bars, padding=4)
    missed.margins(x=0.15)
    fig.savefig(output, dpi=180)
