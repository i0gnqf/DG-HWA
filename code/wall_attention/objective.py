from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .network import Readout
from .settings import Plan
from .volumes import Sample


class Losses(NamedTuple):
    total: Tensor
    bce: Tensor
    centre: Tensor
    style: Tensor
    consistency: Tensor


def divergence(p: Tensor, q: Tensor) -> Tensor:
    if p.shape != q.shape:
        raise ValueError("Rollout maps must correspond spatially")
    left = p.flatten(1).float().clamp_min(1e-12)
    right = q.flatten(1).float().clamp_min(1e-12)
    left = left / left.sum(1, keepdim=True)
    right = right / right.sum(1, keepdim=True)
    return torch.sum(left * (left.log() - right.log()), dim=1).mean()


class TrainingObjective(nn.Module):
    def __init__(self, encoder: nn.Module, plan: Plan):
        super().__init__()
        self.encoder = encoder
        self.plan = plan

    def forward(self, batch: Sample) -> Losses:
        terms = self.plan.terms
        weights = self.plan.objectives
        base: Readout = (
            self.encoder(batch.image, trace=False)
            if self.plan.encoder == "wall"
            else self.encoder(batch.image)
        )
        bce = F.binary_cross_entropy_with_logits(base.logit, batch.event)
        centre = bce.new_zeros(())
        style = bce.new_zeros(())
        consistency = bce.new_zeros(())
        if "centre" in terms:
            if base.site is None:
                raise ValueError("Missing site discriminator")
            centre = F.cross_entropy(base.site, batch.centre)
        paired = "consistency" in terms
        if paired or "style" in terms:
            views: list[Readout] = [
                self.encoder(batch.image, perturb=True, trace=paired) for _ in range(2)
            ]
            if "style" in terms:
                logits = torch.stack([result.logit for result in views])
                style = F.binary_cross_entropy_with_logits(
                    logits, batch.event.expand_as(logits)
                )
            if paired:
                p, q = views[0].attention, views[1].attention
                if p is None or q is None:
                    raise ValueError("Missing perturbed attention maps")
                consistency = divergence(p, q)
        total = (
            bce
            + weights.centre * centre
            + weights.style * style
            + weights.consistency * consistency
        )
        return Losses(total, bce, centre, style, consistency)
