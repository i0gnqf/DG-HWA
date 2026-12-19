from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .geometry import PHASES, Shape, Spacing

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"
TERMS = ("centre", "style", "consistency")


@dataclass(frozen=True)
class Scan:
    shape: Shape
    spacing: Spacing
    patch: Shape
    stages: tuple[int, ...]
    widths: tuple[int, ...]
    heads: tuple[int, ...]
    windows: tuple[Shape, ...]

    @property
    def grid(self) -> Shape:
        x, y, z = self.shape
        a, b, c = self.patch
        return x // a, y // b, z // c

    def grid_at(self, stage: int) -> Shape:
        x, y, z = self.grid
        factor = 2**stage
        return x // factor, y // factor, z // factor

    def validate(self) -> None:
        for vector in self.stages, self.widths, self.heads, self.windows:
            if len(vector) != 4:
                raise ValueError("Four stages are required")
        for dims in self.shape, self.spacing, self.patch, *self.windows:
            if len(dims) != 3 or min(dims) <= 0:
                raise ValueError("Expected three positive dimensions")
        if self.shape[0] != self.shape[1]:
            raise ValueError("In-plane quarter turns need a square field")
        if prod(self.grid) * prod(self.patch) != prod(self.shape):
            raise ValueError("Partial patches are not supported")
        if any(n % 8 for n in self.grid):
            raise ValueError("Three token merges must divide the patch grid")
        for width, heads, blocks in zip(self.widths, self.heads, self.stages, strict=True):
            if min(width, heads, blocks) <= 0 or width % heads:
                raise ValueError("Invalid block width, depth or head count")


@dataclass(frozen=True)
class Optimization:
    epochs: int
    batch: int
    lr: float
    decay: float
    seeds: tuple[int, ...]
    folds: int
    world_size: int


@dataclass(frozen=True)
class Objectives:
    centre: float
    style: float
    consistency: float
    probability: float
    beta: float


@dataclass(frozen=True)
class Analysis:
    sensitivity: float
    replicates: int
    bins: int


@dataclass(frozen=True)
class Engineering:
    expansion: int
    jitter: float
    precision: str
    device: str
    workers: int
    split_seed: int
    augmentation: bool


@dataclass(frozen=True)
class Plan:
    scan: Scan
    optimization: Optimization
    objectives: Objectives
    analysis: Analysis
    engineering: Engineering
    name: str
    encoder: str
    phases: tuple[str, ...]
    terms: tuple[str, ...]

    def validate(self) -> None:
        self.scan.validate()
        train = self.optimization
        dg = self.objectives
        defaults = self.engineering
        if not train.seeds or len(train.seeds) != len(set(train.seeds)):
            raise ValueError("Provide distinct training seeds")
        if min(train.epochs, train.batch, train.world_size, train.lr) <= 0 or train.decay < 0:
            raise ValueError("Invalid optimizer settings")
        if train.batch % train.world_size or train.folds < 2:
            raise ValueError("Invalid fold count or global batch")
        if not 0 <= dg.probability <= 1 or dg.beta <= 0:
            raise ValueError("Invalid style distribution")
        if min(dg.centre, dg.style, dg.consistency) < 0:
            raise ValueError("Loss weights must be nonnegative")
        if defaults.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("Unsupported arithmetic")
        if defaults.device not in ("cpu", "cuda") or defaults.workers < 0:
            raise ValueError("Unsupported execution settings")
        if defaults.expansion <= 0 or defaults.jitter < 0:
            raise ValueError("Invalid hidden width or intensity jitter")
        if (
            not 0 < self.analysis.sensitivity <= 1
            or min(self.analysis.replicates, self.analysis.bins) < 1
        ):
            raise ValueError("Invalid statistical settings")
        if set(self.terms) - set(TERMS) or set(self.phases) - set(PHASES) or not self.phases:
            raise ValueError("Unrecognized ablation")
        if self.encoder not in ("wall", "global", "slice", "residual", "trees"):
            raise ValueError("Unknown encoder")


def config_dict(config: Any) -> dict[str, Any]:
    data = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise ValueError("Expected a named configuration")
    return {str(k): value for k, value in data.items()}


def load_plan(name: str = "triphasic", overrides: tuple[str, ...] = ()) -> Plan:
    config = OmegaConf.load(PROTOCOL / "main.yaml")
    OmegaConf.set_struct(config, True)
    data = config_dict(OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides))))
    variants = config_dict(OmegaConf.load(PROTOCOL / "comparisons.yaml"))
    if name not in variants:
        raise ValueError("Unknown comparison")
    entry = variants[name]
    scan = {k: tuple(v) for k, v in data["scan"].items()}
    scan["windows"] = tuple(tuple(dims) for dims in scan["windows"])
    settings = data["optimization"]
    settings["seeds"] = tuple(settings["seeds"])
    plan = Plan(
        Scan(**scan),
        Optimization(**settings),
        Objectives(**data["objectives"]),
        Analysis(**data["analysis"]),
        Engineering(**data["engineering"]),
        name,
        entry.get("encoder", "wall"),
        tuple(entry.get("phases", PHASES)),
        tuple(entry.get("terms", TERMS)),
    )
    plan.validate()
    return plan
