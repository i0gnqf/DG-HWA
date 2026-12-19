from typing import NamedTuple, cast

import torch
from torch import Tensor, nn

from .settings import Plan
from .windows import Layout, LocalBlock, Merge, mix_statistics


class Readout(NamedTuple):
    logit: Tensor
    feature: Tensor
    attention: Tensor | None
    site: Tensor | None


class Transition(NamedTuple):
    layout: Layout
    weights: Tensor


def reverse_gradient(x: Tensor) -> Tensor:
    return x.detach() * 2 - x


def rollout(seed: Tensor, transitions: list[list[Transition]]) -> Tensor:
    mass = seed.float()
    for stage, blocks in reversed(list(enumerate(transitions))):
        for link in reversed(blocks):
            mass = link.layout.transport(mass, link.weights)
        if stage:
            for axis in (1, 2, 3):
                mass = mass.repeat_interleave(2, dim=axis)
            mass = mass * 0.125
    return mass / mass.sum((1, 2, 3), keepdim=True).clamp_min(1e-12)


class WindowPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.Tanh(),
            nn.Linear(width // 2, 1, bias=False),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        windows = self.norm(x.flatten(1, 3))
        weights = self.attention(windows).squeeze(-1).softmax(1)
        vector = torch.sum(windows * weights.unsqueeze(-1), dim=1)
        return vector, weights.reshape(x.shape[:-1])


class WallEncoder(nn.Module):
    def __init__(self, plan: Plan):
        super().__init__()
        self.plan = plan
        spec = plan.scan
        self.embed = nn.Conv3d(len(plan.phases), spec.widths[0], spec.patch, stride=spec.patch)
        self.stages = nn.ModuleList()
        self.mergers = nn.ModuleList()
        for index, depth in enumerate(spec.stages):
            blocks = nn.ModuleList()
            width = spec.widths[index]
            for layer in range(depth):
                block = LocalBlock(
                    spec.grid_at(index),
                    spec.windows[index],
                    width,
                    spec.heads[index],
                    plan.engineering.expansion,
                    shifted=layer % 2 == 1,
                )
                blocks.append(block)
            self.stages.append(blocks)
            if index + 1 < len(spec.widths):
                self.mergers.append(Merge(width, spec.widths[index + 1]))
        final = spec.widths[-1]
        self.pool = WindowPool(final)
        self.classifier = nn.Linear(final, 1)
        self.centre = None
        if "centre" in plan.terms:
            self.centre = nn.Sequential(
                nn.Linear(final, final // 4), nn.GELU(), nn.Linear(final // 4, 2)
            )

    def forward(self, image: Tensor, perturb: bool = False, trace: bool = True) -> Readout:
        if image.shape[1:] != (len(self.plan.phases), *self.plan.scan.shape):
            raise ValueError("Unexpected CTA channels or field of view")
        x = self.embed(image).permute(0, 2, 3, 4, 1)
        links: list[list[Transition]] = []
        for stage, blocks in enumerate(self.stages):
            if stage:
                x = self.mergers[stage - 1](x)
            layers = cast(nn.ModuleList, blocks)
            if stage == 0 and perturb and self.training:
                layout = cast(LocalBlock, layers[0]).layout
                groups = layout.split(x)
                x = layout.join(mix_statistics(groups, self.plan.objectives))
            links.append([])
            for layer in layers:
                block = cast(LocalBlock, layer)
                x, weights = block(x)
                if trace:
                    links[-1].append(Transition(block.layout, weights))
        vector, seed = self.pool(x)
        logit = self.classifier(vector).squeeze(-1)
        attention = rollout(seed, links) if trace else None
        centre = self.centre(reverse_gradient(vector)) if self.centre is not None else None
        return Readout(logit, vector, attention, centre)
