from math import prod
from typing import Callable

import torch
from torch import Tensor, nn

from .network import Readout, WallEncoder, WindowPool
from .settings import Plan
from .windows import LocalBlock, Merge


class Comparator(nn.Module):
    features: Callable[[Tensor], Tensor]

    def __init__(self, width: int):
        super().__init__()
        self.score = nn.Linear(width, 1)

    def forward(self, image: Tensor) -> Readout:
        vector = self.features(image)
        return Readout(self.score(vector).squeeze(-1), vector, None, None)


class GlobalVolume(Comparator):
    def __init__(self, plan: Plan):
        width = 512
        super().__init__(width)
        patch = (8, 8, 8)
        length = prod(n // p for n, p in zip(plan.scan.shape, patch, strict=True))
        self.project = nn.Conv3d(len(plan.phases), width, patch, stride=patch)
        self.position = nn.Parameter(torch.empty(1, length, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                8,
                width * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(10)
        )
        self.norm = nn.LayerNorm(width)

    def features(self, image: Tensor) -> Tensor:
        tokens = self.project(image).flatten(2).transpose(1, 2)
        hidden = tokens + self.position
        for block in self.blocks:
            hidden = block(hidden)
        vector: Tensor = self.norm(hidden).mean(1)
        return vector


class SliceHierarchy(Comparator):
    def __init__(self, plan: Plan):
        spec = plan.scan
        super().__init__(spec.widths[-1])
        self.embed = nn.Conv2d(
            len(plan.phases), spec.widths[0], spec.patch[:2], stride=spec.patch[:2]
        )
        self.levels = nn.ModuleList()
        for i, width in enumerate(spec.widths):
            x, y, _ = spec.grid_at(i)
            wx, wy, _ = spec.windows[i]
            layers = nn.ModuleList()
            if i:
                layers.append(Merge(spec.widths[i - 1], width, True))
            for j in range(spec.stages[i]):
                layers.append(
                    LocalBlock((x, y, 1), (wx, wy, 1), width, spec.heads[i], 6, j % 2 == 1)
                )
            self.levels.append(layers)
        self.pool = WindowPool(spec.widths[-1])

    def slice_group(self, slices: Tensor) -> Tensor:
        x = self.embed(slices).permute(0, 2, 3, 1).unsqueeze(3)
        for level in self.levels.children():
            for layer in level.children():
                output = layer(x)
                x = output[0] if isinstance(output, tuple) else output
        summary: Tensor = x.mean((1, 2, 3))
        return summary

    def features(self, image: Tensor) -> Tensor:
        batch, _, _, _, slices = image.shape
        stacked = image.movedim(-1, 1).flatten(0, 1)
        features = torch.cat([self.slice_group(x) for x in torch.split(stacked, 16)])
        sequence = features.view(batch, 1, 1, slices, -1)
        pooled: Tensor = self.pool(sequence)[0]
        return pooled


def conv_norm(source: int, target: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(source, target, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm3d(target),
    )


class Bottleneck(nn.Module):
    def __init__(self, source: int, width: int, stride: int):
        super().__init__()
        output = width * 4
        self.path = nn.Sequential(
            conv_norm(source, width, 1),
            nn.ReLU(inplace=True),
            conv_norm(width, width, 3, stride),
            nn.ReLU(inplace=True),
            conv_norm(width, output, 1),
        )
        self.short = (
            conv_norm(source, output, 1, stride)
            if stride != 1 or output != source
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.path(x) + self.short(x))


class ResidualVolume(Comparator):
    def __init__(self, plan: Plan):
        super().__init__(2048)
        modules: list[nn.Module] = [
            conv_norm(len(plan.phases), 64, 7, 2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(3, 2, 1),
        ]
        source = 64
        for stage, count in enumerate((3, 4, 6, 3)):
            width = 64 * 2**stage
            for layer in range(count):
                stride = 2 if stage and layer == 0 else 1
                modules.append(Bottleneck(source, width, stride))
                source = width * 4
        modules.append(nn.AdaptiveAvgPool3d(1))
        self.extract = nn.Sequential(*modules)

    def features(self, image: Tensor) -> Tensor:
        pooled: Tensor = self.extract(image).flatten(1)
        return pooled


def build(plan: Plan) -> nn.Module:
    if plan.encoder == "wall":
        return WallEncoder(plan)
    if plan.encoder == "global":
        return GlobalVolume(plan)
    if plan.encoder == "slice":
        return SliceHierarchy(plan)
    if plan.encoder == "residual":
        return ResidualVolume(plan)
    raise ValueError("Tree comparison uses the radiomic feature matrix")
