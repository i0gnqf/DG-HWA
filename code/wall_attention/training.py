import logging
import os
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler

from .alternatives import build
from .measures import Report, Vector
from .network import Readout
from .objective import Losses, TrainingObjective
from .settings import Plan
from .spatial import LocalizationAudit
from .storage import atomic_output, signature
from .volumes import Patient, Sample, Volumes

LOG = logging.getLogger("wall.training")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class Runtime:
    rank: int
    size: int
    device: torch.device

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def wait(self) -> None:
        if self.size > 1:
            distributed.barrier()

    def share(self, objects: Report) -> Report:
        payload = [objects]
        if self.size > 1:
            distributed.broadcast_object_list(payload, src=0)
        return payload[0]


@contextmanager
def execution(plan: Plan) -> Iterator[Runtime]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if size != plan.optimization.world_size:
        raise ValueError("Requested world size differs from launcher")
    gpu = plan.engineering.device == "cuda"
    if gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required by this protocol")
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if size > 1:
        distributed.init_process_group("nccl" if gpu else "gloo")
    try:
        yield Runtime(rank, size, device)
    finally:
        if size > 1:
            distributed.destroy_process_group()


def rng_state(runtime: Runtime) -> Report:
    algorithm, keys, pos, gaussian, cached = np.random.get_state()
    state: Report = {
        "python": random.getstate(),
        "numpy": (algorithm, np.asarray(keys, dtype=np.uint32).tolist(), pos, gaussian, cached),
        "cpu": torch.get_rng_state(),
    }
    if runtime.device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(runtime.device)
    return state


def restore_rng(state: Report, runtime: Runtime) -> None:
    random.setstate(state["python"])
    name, keys, pos, active, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, active, cached))
    torch.set_rng_state(state["cpu"])
    if runtime.device.type == "cuda":
        torch.cuda.set_rng_state(state["device"], runtime.device)


def to_device(batch: Sample, device: torch.device) -> Sample:
    return Sample(*(t.to(device, non_blocking=device.type == "cuda") for t in batch))


@dataclass
class Epoch:
    index: int
    updates: int
    samples: int
    lr: float
    losses: dict[str, float]


class Session:
    def __init__(self, plan: Plan, runtime: Runtime, seed: int):
        self.plan = plan
        self.seed = seed
        self.runtime = runtime
        set_seed(seed)
        self.encoder = build(plan).to(runtime.device)
        objective = TrainingObjective(self.encoder, plan)
        self.system: nn.Module = objective
        if runtime.size > 1:
            ids = [runtime.device.index] if runtime.device.type == "cuda" else None
            self.system = DistributedDataParallel(objective, device_ids=ids)
            set_seed(seed + runtime.rank)
        params = plan.optimization
        self.optimizer = AdamW(
            self.encoder.parameters(), lr=params.lr, weight_decay=params.decay
        )
        self.schedule = CosineAnnealingLR(self.optimizer, T_max=params.epochs)
        precision = plan.engineering.precision
        self.dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
            precision
        ]
        self.scaler = GradScaler(runtime.device.type, enabled=precision == "fp16")
        self.history: list[Epoch] = []

    def update(self, sample: Sample) -> Tensor:
        self.system.train()
        self.optimizer.zero_grad(set_to_none=True)
        batch = to_device(sample, self.runtime.device)
        with torch.autocast(
            self.runtime.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            losses: Losses = self.system(batch)
        if not torch.isfinite(losses.total):
            raise FloatingPointError("Nonfinite objective")
        torch.autograd.backward(self.scaler.scale(losses.total))
        self.scaler.unscale_(self.optimizer)
        gradients = [p.grad for p in self.encoder.parameters() if p.grad is not None]
        if not gradients:
            raise RuntimeError("No gradient reached the encoder")
        norms = torch.stack([g.detach().norm() for g in gradients])
        if not torch.isfinite(norms).all() and not self.scaler.is_enabled():
            raise FloatingPointError("Nonfinite training gradient")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return torch.stack([value.detach().float() for value in losses])

    def train_epoch(self, loader: DataLoader[Sample], index: int) -> Epoch:
        totals = torch.zeros(
            len(Losses._fields) + 1, device=self.runtime.device, dtype=torch.float64
        )
        lr = float(self.optimizer.param_groups[0]["lr"])
        updates = 0
        for sample in loader:
            n = len(sample.event)
            old_scale = self.scaler.get_scale()
            values = self.update(sample)
            if self.scaler.get_scale() >= old_scale:
                updates += 1
            totals[:-1] += n * values
            totals[-1] += n
        if self.runtime.size > 1:
            distributed.all_reduce(totals)
        count = int(totals[-1])
        if not count or not updates:
            raise RuntimeError("No completed optimizer steps")
        mean = (totals[:-1] / count).tolist()
        epoch = Epoch(index, updates, count, lr, dict(zip(Losses._fields, mean, strict=True)))
        self.schedule.step()
        self.history.append(epoch)
        return epoch

    def save(self, target: Path, cohort: str) -> None:
        local = rng_state(self.runtime)
        states: list[Report] = [{} for _ in range(self.runtime.size)]
        if self.runtime.size > 1:
            distributed.all_gather_object(states, local)
        else:
            states[0] = local
        if self.runtime.primary:
            record = {
                "plan": signature(asdict(self.plan)),
                "seed": self.seed,
                "cohort": cohort,
                "encoder": self.encoder.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "schedule": self.schedule.state_dict(),
                "scaler": self.scaler.state_dict(),
                "history": [asdict(epoch) for epoch in self.history],
                "streams": states,
            }
            with atomic_output(target) as stream:
                torch.save(record, stream)
        self.runtime.wait()

    def load(self, target: Path, cohort: str) -> None:
        record = torch.load(target, map_location="cpu", weights_only=True)
        if record["plan"] != signature(asdict(self.plan)) or record["cohort"] != cohort:
            raise ValueError("Parameters or patient partition changed")
        if record["seed"] != self.seed:
            raise ValueError("Inconsistent training seed")
        self.encoder.load_state_dict(record["encoder"])
        self.optimizer.load_state_dict(record["optimizer"])
        self.schedule.load_state_dict(record["schedule"])
        self.scaler.load_state_dict(record["scaler"])
        self.history = [Epoch(**row) for row in record["history"]]
        restore_rng(record["streams"][self.runtime.rank], self.runtime)


def fit(
    cases: Sequence[Patient], plan: Plan, runtime: Runtime, seed: int, path: Path
) -> Session:
    volumes = Volumes(cases, plan, training=True)
    cohort = signature({"rows": [(case.case, case.event) for case in cases]})
    sampler: DistributedSampler[Sample] = DistributedSampler(
        volumes, num_replicas=runtime.size, rank=runtime.rank, shuffle=True, seed=seed
    )
    loader = DataLoader(
        volumes,
        batch_size=plan.optimization.batch // runtime.size,
        sampler=sampler,
        num_workers=plan.engineering.workers,
        pin_memory=runtime.device.type == "cuda",
    )
    session = Session(plan, runtime, seed)
    if path.is_file():
        session.load(path, cohort)
    if "centre" in plan.terms and len({case.site for case in cases}) == 1 and runtime.primary:
        LOG.warning(
            "Site A only. The adversary observes one class and cannot establish site invariance."
        )
    for epoch in range(len(session.history), plan.optimization.epochs):
        sampler.set_epoch(epoch)
        metrics = session.train_epoch(loader, epoch)
        session.save(path, cohort)
        if runtime.primary:
            LOG.info(
                "epoch=%d lr=%.6g loss=%.6f", epoch + 1, metrics.lr, metrics.losses["total"]
            )
    return session


@dataclass(frozen=True)
class Assessment:
    probabilities: Vector
    features: Vector
    localization: Report | None


@torch.no_grad()
def assess(session: Session, held: Sequence[Patient]) -> Assessment:
    session.encoder.eval()
    dataset = Volumes(held, session.plan, training=False)
    batches = DataLoader(dataset, batch_size=session.plan.optimization.batch, shuffle=False)
    risks, features = [], []
    maps = (
        LocalizationAudit(session.plan)
        if held[0].cohort != "development" and session.plan.encoder == "wall"
        else None
    )
    for batch in batches:
        image = batch.image.to(session.runtime.device)
        result: Readout = (
            session.encoder(image, trace=maps is not None)
            if session.plan.encoder == "wall"
            else session.encoder(image)
        )
        if maps is not None:
            if result.attention is None:
                raise ValueError("Missing spatial assessment")
            maps.observe(held, result.attention)
        if result.logit.shape != batch.event.shape:
            raise ValueError("Incomplete assessment")
        features.append(result.feature.cpu())
        risks.append(result.logit.sigmoid().cpu())
    return Assessment(
        torch.cat(risks).double().numpy(),
        torch.cat(features).double().numpy(),
        maps.summary() if maps else None,
    )
