from math import prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import Shape
from .settings import Objectives


def mesh(shape: Shape) -> Tensor:
    axes = [torch.arange(n) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def bias_index(window: Shape) -> Tensor:
    points = mesh(window)
    delta = points[:, None] - points[None, :] + torch.tensor(window) - 1
    _, height, depth = window
    plane = delta[..., 0] * (2 * height - 1) + delta[..., 1]
    return plane * (2 * depth - 1) + delta[..., 2]


class Layout(nn.Module):
    indices: Tensor
    inverse: Tensor
    allowed: Tensor

    def __init__(self, grid: Shape, window: Shape, shifted: bool):
        super().__init__()
        self.grid = grid
        self.window = window
        self.tokens = prod(window)
        self.count = prod(grid)
        spans = torch.tensor(window)
        sizes = torch.tensor(grid)
        offsets = spans // 2 if shifted else torch.zeros_like(spans)
        blocks = (sizes + spans - 1) // spans
        nx, ny, nz = blocks.tolist()
        origins = mesh((nx, ny, nz)) * spans
        points = origins[:, None, :] + mesh(window)[None, :, :] + offsets
        regions = points // (blocks * spans)
        coords = points % (blocks * spans)
        valid = (coords < sizes).all(-1)
        flat = (coords[:, :, 0] * grid[1] + coords[:, :, 1]) * grid[2] + coords[:, :, 2]
        indices = torch.where(valid, flat, self.count)
        inverse = torch.argsort(indices.flatten())[: self.count]
        same = (regions[:, :, None, :] == regions[:, None, :, :]).all(-1)
        allowed = same & valid.unsqueeze(1) & valid.unsqueeze(2)
        allowed = allowed | torch.eye(self.tokens, dtype=torch.bool)
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("inverse", inverse, persistent=False)
        self.register_buffer("allowed", allowed, persistent=False)

    def split(self, x: Tensor) -> Tensor:
        if tuple(x.shape[1:4]) != self.grid:
            raise ValueError("Input tokens disagree with the attention grid")
        flat = x.flatten(1, 3)
        padded = F.pad(flat, (0, 0, 0, 1))
        return padded[:, self.indices, :]

    def join(self, windows: Tensor) -> Tensor:
        tokens = windows.flatten(1, 2).index_select(1, self.inverse)
        return tokens.view(tokens.shape[0], *self.grid, tokens.shape[-1])

    def transport(self, mass: Tensor, attention: Tensor) -> Tensor:
        rows = self.split(mass.unsqueeze(-1)).squeeze(-1)
        product = torch.matmul(rows.unsqueeze(-2), attention).transpose(-1, -2)
        return self.join((product + rows.unsqueeze(-1)) * 0.5).squeeze(-1)


def mix_statistics(x: Tensor, spec: Objectives) -> Tensor:
    batch, count, _, _ = x.shape
    if batch < 2 or count < 2 or torch.rand((), device=x.device) >= spec.probability:
        return x
    samples = torch.randperm(batch, device=x.device)
    donor = torch.empty_like(samples)
    donor[samples] = samples.roll(1)
    ranks = torch.rand((batch, count), device=x.device).argsort(dim=1)
    chosen = (ranks < count // 2)[:, :, None, None]
    beta = torch.distributions.Beta(spec.beta, spec.beta)
    retain = beta.sample((batch, count, 1, 1)).to(device=x.device, dtype=x.dtype)
    mean = x.detach().mean(2, keepdim=True)
    deviation = (x.detach().var(2, unbiased=False, keepdim=True) + 1e-6).sqrt()
    mixed_mean = torch.lerp(mean[donor], mean, retain)
    mixed_sd = torch.lerp(deviation[donor], deviation, retain)
    alternate = (x - mean) / deviation * mixed_sd + mixed_mean
    return torch.where(chosen, alternate, x)


class LocalBlock(nn.Module):
    offsets: Tensor

    def __init__(
        self, grid: Shape, window: Shape, width: int, heads: int, expansion: int, shifted: bool
    ):
        super().__init__()
        self.layout = Layout(grid, window, shifted)
        self.heads = heads
        self.size = width // heads
        self.scale = self.size**-0.5
        self.input_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        distances = prod(2 * n - 1 for n in window)
        self.bias = nn.Parameter(torch.zeros(distances, heads))
        self.register_buffer("offsets", bias_index(window), persistent=False)
        nn.init.trunc_normal_(self.bias, std=0.02)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Linear(width * expansion, width),
        )

    def attend(self, groups: Tensor) -> tuple[Tensor, Tensor]:
        batch, count, length, width = groups.shape
        packed = self.qkv(groups).view(batch, count, length, 3, self.heads, self.size)
        query, key, value = packed.permute(3, 0, 1, 4, 2, 5).unbind(0)
        logits = (query * self.scale) @ key.transpose(-2, -1)
        position = self.bias[self.offsets].permute(2, 0, 1)
        logits = logits + position.to(logits.dtype)
        logits = logits.masked_fill(~self.layout.allowed[None, :, None], float("-inf"))
        weights = logits.softmax(-1)
        attended = (weights @ value).transpose(2, 3).reshape(batch, count, length, width)
        return self.projection(attended), weights.mean(2).float()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        grouped = self.layout.split(self.input_norm(x))
        update, weights = self.attend(grouped)
        hidden = x + self.layout.join(update)
        return hidden + self.feedforward(hidden), weights


class Merge(nn.Module):
    def __init__(self, source: int, target: int, in_plane: bool = False):
        super().__init__()
        self.depth = 1 if in_plane else 2
        grouped = 4 * self.depth * source
        self.norm = nn.LayerNorm(grouped)
        self.reduce = nn.Linear(grouped, target, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, nx, ny, nz, width = x.shape
        shape = (batch, nx // 2, 2, ny // 2, 2, nz // self.depth, self.depth, width)
        grouped = x.reshape(shape).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4)
        merged: Tensor = self.reduce(self.norm(grouped))
        return merged
