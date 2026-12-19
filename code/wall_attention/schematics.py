from dataclasses import dataclass
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .figures import GRAY, NAVY, ORANGE, TEAL
from .measures import Report
from .settings import Plan
from .storage import read_report


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float
    heading: str
    lines: tuple[str, ...]
    color: str

    def draw(self, ax: Axes) -> None:
        boundary = FancyBboxPatch(
            (self.x, self.y),
            self.width,
            self.height,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            edgecolor=self.color,
            facecolor="white",
            linewidth=1.3,
        )
        ax.add_patch(boundary)
        middle = self.x + self.width / 2
        top = self.y + self.height
        ax.text(
            middle,
            top - 0.33,
            self.heading,
            color=self.color,
            ha="center",
            va="center",
            size=12,
            weight="bold",
        )
        step = (self.height - 0.65) / len(self.lines)
        for index, row in enumerate(self.lines):
            y = top - 0.55 - (index + 0.5) * step
            ax.text(middle, y, row, color=NAVY, ha="center", va="center", size=10)

    def connect(self, ax: Axes, other: "Box") -> None:
        if self.y == other.y:
            begin = (self.x + self.width + 0.05, self.y + self.height / 2)
            end = (other.x - 0.05, other.y + other.height / 2)
        else:
            begin = (self.x + self.width / 2, self.y - 0.05)
            end = (other.x + other.width / 2, other.y + other.height + 0.05)
        arrow = FancyArrowPatch(begin, end, arrowstyle="-|>", mutation_scale=13, color=GRAY)
        ax.add_patch(arrow)


def canvas(title: str, subtitle: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(15, 8), facecolor="#f6f9fa")
    FigureCanvasAgg(figure)
    panel = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    panel.set_xlim(0, 15)
    panel.set_ylim(0, 8)
    panel.set_axis_off()
    panel.text(0.65, 7.35, title, size=20, weight="bold", color=NAVY)
    panel.text(0.65, 6.94, subtitle, size=11, color=GRAY)
    return figure, panel


def cohort_box(x: float, heading: str, role: str, data: Report) -> Box:
    baseline = data["baseline"]
    event = baseline["event"]
    values = (
        role,
        f"{baseline['n']:,} index examinations",
        f"{event['numerator']:,} events ({event['value']:.1f}%)",
    )
    return Box(x, 4.4, 4, 1.9, heading, values, NAVY)


def draw_flow(root: Path, output: Path) -> None:
    directory = root / "triphasic"
    a = read_report(directory / "development.json")
    b = read_report(directory / "external.json")
    prospective = read_report(directory / "prospective.json")
    history = prospective["history"]
    screen = history["screen"]
    availability = screen["availability"]
    workload = history["workload"]
    reviewed = workload["reviewed_24h"]
    acted = workload["action_7d"]
    safety = history["safety"]
    counts = safety["operating"]["confusion"]
    fig, ax = canvas(
        "Validation sequence and cohort flow",
        "One index examination per patient in each analysis",
    )
    sequence = [
        cohort_box(0.65, "Site A", "Development and threshold selection", a),
        cohort_box(5.5, "Site B", "Frozen external assessment", b),
        cohort_box(10.35, "Both sites", "Scored prospective examinations", prospective),
    ]
    for item in sequence:
        item.draw(ax)
    for before, after in zip(sequence, sequence[1:]):
        before.connect(ax, after)
    screening = Box(
        0.65,
        1.15,
        4,
        2.2,
        "Coverage",
        (
            f"{screen['examinations']:,} eligible examinations",
            f"{screen['patients']:,} eligible patients",
            f"{availability['value']:.1f}% scored",
            f"{sum(screen['unscored'].values()):,} without a score",
        ),
        TEAL,
    )
    decisions = Box(
        5.5,
        1.15,
        4,
        2.2,
        "Review records",
        (
            f"{reviewed['denominator']:,} alerts",
            f"{reviewed['numerator']:,} reviewed within 24 h",
            f"{acted['numerator']:,} actions within 7 days",
            f"{workload['overrides']['numerator']:,} overrides",
        ),
        TEAL,
    )
    outcomes = Box(
        10.35,
        1.15,
        4,
        2.2,
        "Event status",
        (
            f"{counts['tp']:,} detected events",
            f"{counts['fn']:,} missed events",
            f"{counts['fp']:,} false alerts",
            f"{counts['tn']:,} true negatives",
        ),
        ORANGE,
    )
    for entry in (screening, decisions, outcomes):
        entry.draw(ax)
    screening.connect(ax, decisions)
    decisions.connect(ax, outcomes)
    ax.text(0.65, 3.67, "Prospective records", color=NAVY, size=12, weight="bold")
    ax.text(
        0.65,
        0.54,
        "The operating point is fixed before external and prospective evaluation.",
        color=GRAY,
    )
    fig.savefig(output, dpi=180)


def dimensions(shape: tuple[int, ...]) -> str:
    return " × ".join(str(value) for value in shape)


def draw_hierarchy(plan: Plan, output: Path) -> None:
    scan = plan.scan
    dg = plan.objectives
    subtitle = f"{len(plan.phases)} phases   /   {dimensions(scan.shape)} voxels   /   {dimensions(scan.patch)} patch kernel"
    fig, ax = canvas("DG-HWA token hierarchy", subtitle)
    previous = None
    for i in range(len(scan.stages)):
        block = Box(
            0.65 + 3.55 * i,
            4.2,
            3.03,
            2.15,
            f"Stage {i+1}",
            (
                f"{dimensions(scan.grid_at(i))} grid",
                f"Width {scan.widths[i]}",
                f"{scan.stages[i]} blocks, {scan.heads[i]} heads",
                f"{dimensions(scan.windows[i])} window",
            ),
            NAVY,
        )
        block.draw(ax)
        if previous is not None:
            previous.connect(ax, block)
        previous = block
    ax.text(0.65, 3.64, "Training objectives", weight="bold", color=NAVY, size=12)
    groups = (
        ("Outcome", ("Pooled features", "Binary cross-entropy", "Unit weight")),
        ("Centre", ("Gradient reversal", "Two-layer discriminator", f"Weight {dg.centre:.2f}")),
        (
            "Style",
            (
                "Half of the windows",
                f"p = {dg.probability:g}, beta shape {dg.beta:g}",
                f"Weight {dg.style:.2f}",
            ),
        ),
        ("Consistency", ("Two rollout maps", "KL divergence", f"Weight {dg.consistency:.2f}")),
    )
    for i, (title, details) in enumerate(groups):
        node = Box(0.65 + 3.55 * i, 1.2, 3.03, 1.95, title, details, TEAL)
        node.draw(ax)
    note = (
        "The centre loss receives one label in a development cohort drawn solely from Site A."
    )
    ax.text(0.65, 0.52, note, color=ORANGE, size=11)
    fig.savefig(output, dpi=180)
