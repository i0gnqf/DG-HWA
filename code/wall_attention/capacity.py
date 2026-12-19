from collections import Counter
from math import ceil, prod
from pathlib import Path

from omegaconf import OmegaConf
from torch import nn

from .alternatives import build
from .measures import Report
from .settings import PROTOCOL, Plan, config_dict, load_plan
from .storage import save_report


def partition_parameters(module: nn.Module) -> dict[str, int]:
    partitions: Counter[str] = Counter()
    counted = set()
    for name, tensor in module.named_parameters():
        if id(tensor) in counted:
            raise ValueError("Unexpected repeated weight")
        counted.add(id(tensor))
        tokens = name.split(".")
        section = ".".join(tokens[:2]) if tokens[0] in ("stages", "mergers") else tokens[0]
        partitions[section] += tensor.numel()
    return dict(partitions)


def block_parameters(
    width: int, heads: int, window: tuple[int, int, int], expansion: int
) -> int:
    inner = width * expansion
    projections = 4 * (width**2 + width)
    relative = heads * prod(2 * size - 1 for size in window)
    normalizations = 4 * width
    feedforward = 2 * inner * width + inner + width
    return projections + relative + normalizations + feedforward


def expected_partitions(plan: Plan) -> dict[str, int]:
    scan = plan.scan
    channels = len(plan.phases)
    first = scan.widths[0]
    final = scan.widths[-1]
    sizes = {
        "embed": first * (prod(scan.patch) * channels + 1),
        "pool": 2 * final + (final + 2) * (final // 2),
        "classifier": final + 1,
    }
    if "centre" in plan.terms:
        sizes["centre"] = (final + 1) * (final // 4) + 2 * (final // 4 + 1)
    for i, width in enumerate(scan.widths):
        layer = block_parameters(
            width, scan.heads[i], scan.windows[i], plan.engineering.expansion
        )
        sizes[f"stages.{i}"] = scan.stages[i] * layer
        if i < 3:
            sizes[f"mergers.{i}"] = 8 * width * (scan.widths[i + 1] + 2)
    return sizes


def attention_work(plan: Plan) -> list[Report]:
    geometry = plan.scan
    records = []
    for stage, window in enumerate(geometry.windows):
        grid = geometry.grid_at(stage)
        counts = [ceil(n / w) for n, w in zip(grid, window, strict=True)]
        length = prod(window)
        windows = prod(counts)
        tokens = prod(grid)
        heads = geometry.heads[stage]
        layers = geometry.stages[stage]
        dense = heads * layers * tokens * tokens
        local = heads * layers * windows * length**2
        records.append(
            {
                "level": stage + 1,
                "grid": grid,
                "tokens": tokens,
                "padded_tokens": windows * length - tokens,
                "windows": windows,
                "allocated_local_scores_per_pass": local,
                "dense_scores_at_same_resolution": dense,
                "relative_allocation": local / dense,
            }
        )
    return records


def volume_budget(plan: Plan) -> Report:
    batch = plan.optimization.batch
    devices = plan.optimization.world_size
    samples = batch // devices
    image_values = prod(plan.scan.shape) * len(plan.phases)
    patch_values = prod(plan.scan.grid) * plan.scan.widths[0]
    passes = 3 if set(plan.terms) & {"style", "consistency"} else 1
    rows = attention_work(plan)
    depth = 4 if plan.engineering.precision == "fp32" else 2
    return {
        "stages": rows,
        "local_batch": samples,
        "encoder_passes_per_update": passes,
        "input_float32_bytes": 4 * samples * image_values,
        "patch_embedding_bytes_per_view": samples * patch_values * depth,
        "attention_score_elements_across_views": sum(
            r["allocated_local_scores_per_pass"] for r in rows
        )
        * samples
        * passes,
    }


def measure_variant(plan: Plan) -> Report:
    if plan.encoder == "trees":
        return {"model": "trees", "neural_parameters": None}
    module = build(plan)
    actual = partition_parameters(module)
    trainable = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    report: Report = {
        "model": plan.encoder,
        "neural_parameters": sum(actual.values()),
        "trainable": trainable,
        "partitions": actual,
        "weight_bytes": sum(p.element_size() * p.numel() for p in module.parameters()),
        "buffer_bytes": sum(b.element_size() * b.numel() for b in module.buffers()),
    }
    if plan.encoder == "wall":
        independent = expected_partitions(plan)
        if actual != independent:
            differing = sorted(
                k
                for k in actual.keys() | independent.keys()
                if actual.get(k) != independent.get(k)
            )
            raise ValueError(f"Parameter audit mismatch in {differing}")
        report["weight_count_check"] = "PASS"
        report["work"] = volume_budget(plan)
    return report


def count_models(path: Path) -> None:
    variants = config_dict(OmegaConf.load(PROTOCOL / "comparisons.yaml"))
    report = {name: measure_variant(load_plan(name)) for name in variants}
    save_report(path, report)
