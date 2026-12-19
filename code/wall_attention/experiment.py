import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .ablation import contrast, ensemble_uncertainty, probe, weighted_sets
from .cohorts import cohort_report, comparators, external_audit, incremental_value, outcomes
from .measures import Report, Vector, auc, independent_difference, lock_cut
from .monitor import historical, read_encounters
from .radiomics import boosted, feature_table
from .settings import Plan
from .storage import atomic_output, digest, read_report, save_report, signature
from .training import Runtime, assess, fit
from .volumes import Patient, Split, folds, independent, read_index

LOG = logging.getLogger("wall.study")


@dataclass(frozen=True)
class Sources:
    development: Path
    external: Path
    prospective: Path | None = None
    encounters: Path | None = None


@dataclass(frozen=True)
class Locked:
    chosen_seed: int
    thresholds: dict[str, float]
    oof: Vector
    fingerprint: str


def case_digest(cases: Sequence[Patient]) -> str:
    entries = []
    for item in cases:
        data = asdict(item)
        data["crop"] = digest(item.crop)
        entries.append(data)
    if len({r["crop"] for r in entries}) != len(entries):
        raise ValueError("Duplicate volume archive")
    return signature({"examinations": entries})


def bind_protocol(directory: Path, plan: Plan, development_id: str) -> None:
    target = directory / "protocol.json"
    record = {"plan": asdict(plan), "development_sha256": development_id}
    if target.exists():
        if signature(read_report(target)) != signature(record):
            raise ValueError("Use a separate run directory for changed parameters or records")
    else:
        save_report(target, record)


def held_scores(
    cases: Sequence[Patient],
    split: Split,
    plan: Plan,
    runtime: Runtime,
    path: Path,
    seed: int,
    descriptors: Vector | None,
) -> Vector | None:
    train = [cases[i] for i in split.development]
    held = [cases[i] for i in split.held]
    if descriptors is not None:
        return boosted(
            descriptors[split.development],
            [c.event for c in train],
            descriptors[split.held],
            seed,
        )
    session = fit(train, plan, runtime, seed, path)
    if runtime.primary:
        return assess(session, held).probabilities
    return None


def freeze(directory: Path, record: Report) -> None:
    path = directory / "locked.json"
    if path.exists():
        previous = read_report(path)
        if signature(previous) != signature(record):
            raise ValueError("Out-of-fold evidence no longer matches the frozen decision")
    else:
        save_report(path, record)


def cross_validate(
    cases: Sequence[Patient], plan: Plan, runtime: Runtime, directory: Path
) -> Locked:
    splits = folds(cases, plan)
    y = outcomes(cases)
    features = feature_table(cases, plan) if plan.encoder == "trees" else None
    pooled: dict[int, Vector] = {}
    for seed in plan.optimization.seeds:
        current = np.full(len(cases), np.nan)
        for index, split in enumerate(splits):
            path = directory / "folds" / f"seed{seed}_fold{index}.pt"
            held = held_scores(cases, split, plan, runtime, path, seed, features)
            if runtime.primary:
                if held is None or len(held) != len(split.held):
                    raise ValueError("Missing held-out results")
                if np.any(np.isfinite(current[split.held])):
                    raise ValueError("Repeated validation assignment")
                current[split.held] = held
            runtime.wait()
        if runtime.primary:
            if not np.isfinite(current).all():
                raise ValueError("Incomplete pooled validation")
            pooled[seed] = current
    record: Report = {}
    if runtime.primary:
        best = max(pooled, key=lambda key: auc(y, pooled[key]))
        oof = pooled[best]
        scores = comparators(cases, cases, oof, oof, splits)
        cuts = {
            key: lock_cut(y, value, plan.analysis.sensitivity) for key, value in scores.items()
        }
        record = {
            "chosen_seed": best,
            "thresholds": cuts,
            "oof": oof.tolist(),
            "reference_sha256": signature({"scores": oof.tolist(), "y": y.tolist()}),
            "partition_sha256": signature({"held": [s.held for s in splits]}),
            "protocol_sha256": digest(directory / "protocol.json"),
            "uncertainty": ensemble_uncertainty(y, list(pooled.values())),
        }
        freeze(directory, record)
        summary = cohort_report(cases, scores, cuts, plan.analysis, plan.engineering.split_seed)
        summary["lock_sha256"] = signature(record)
        summary["paired_sha256"] = cache_scores(directory, "development", y, scores)
        save_report(directory / "development.json", summary)
        LOG.info("Frozen thresholds from %d out-of-fold observations", len(oof))
    record = runtime.share(record)
    return Locked(
        record["chosen_seed"], record["thresholds"], np.array(record["oof"]), signature(record)
    )


def cache_scores(
    directory: Path,
    name: str,
    y: np.ndarray[tuple[int, ...], np.dtype[np.int64]],
    scores: dict[str, Vector],
) -> str:
    path = directory / f"{name}_paired.npz"
    with atomic_output(path) as stream:
        np.savez_compressed(stream, labels=y, **scores)
    return digest(path)


def check_lock(directory: Path, locked: Locked) -> None:
    record = read_report(directory / "locked.json")
    if signature(record) != locked.fingerprint:
        raise ValueError("Decision record modified after selection")
    if record["protocol_sha256"] != digest(directory / "protocol.json"):
        raise ValueError("Protocol changed after selection")


def validation_set(path: Path, cohort: str, others: Sequence[Patient]) -> list[Patient]:
    selected = read_index(path)
    if any(case.cohort != cohort for case in selected):
        raise ValueError("Mislabeled validation cohort")
    independent([*others, *selected])
    if len({digest(c.crop) for c in [*others, *selected]}) != len(others) + len(selected):
        raise ValueError("Repeated image archive in validation")
    return selected


def record_evaluation(
    directory: Path,
    train: Sequence[Patient],
    held: Sequence[Patient],
    wall: Vector,
    locked: Locked,
    plan: Plan,
    logs: Path | None,
) -> Report:
    check_lock(directory, locked)
    scores = comparators(train, held, locked.oof, wall)
    report = cohort_report(
        held, scores, locked.thresholds, plan.analysis, plan.engineering.split_seed
    )
    y = outcomes(held)
    report["lock_sha256"] = locked.fingerprint
    report["cohort_sha256"] = case_digest(held)
    report["conformal_diagnostic"] = weighted_sets(
        outcomes(train), locked.oof, y, wall, np.ones(len(train)), np.ones(len(held))
    )
    name = held[0].cohort
    if name == "external":
        report["audit"] = external_audit(held, wall, plan.analysis.bins)
        report["incremental"] = incremental_value(
            train,
            held,
            locked.oof,
            scores,
            plan.analysis.replicates,
            plan.engineering.split_seed,
        )
    elif logs is not None:
        report["history"] = historical(
            held, read_encounters(logs), wall, locked.oof, locked.thresholds["wall"]
        )
    report["paired_sha256"] = cache_scores(directory, name, y, scores)
    return report


def run_study(sources: Sources, plan: Plan, runtime: Runtime, root: Path) -> None:
    if sources.encounters is not None and sources.prospective is None:
        raise ValueError("Review logs require the prospective cohort")
    directory = root / plan.name
    train = read_index(sources.development)
    if runtime.primary:
        bind_protocol(directory, plan, case_digest(train))
    runtime.wait()
    locked = cross_validate(train, plan, runtime, directory)
    check_lock(directory, locked)
    session = None
    if plan.encoder != "trees":
        session = fit(train, plan, runtime, locked.chosen_seed, directory / "all_A.pt")
    if runtime.primary:
        external = validation_set(sources.external, "external", train)
        if session is not None:
            tested = assess(session, external)
            wall = tested.probabilities
            params = sum(p.numel() for p in session.encoder.parameters())
        else:
            descriptors = feature_table(train, plan)
            wall = boosted(
                descriptors,
                [c.event for c in train],
                feature_table(external, plan),
                locked.chosen_seed,
            )
            params = None
        report = record_evaluation(directory, train, external, wall, locked, plan, None)
        report["parameters"] = params
        if session is not None:
            report["localization"] = tested.localization
        if session is not None and plan.name in ("triphasic", "no_dg"):
            representations = assess(session, train).features
            report["site_probe"] = probe(
                representations,
                tested.features,
                plan.optimization.folds,
                plan.engineering.split_seed,
            )
        save_report(directory / "external.json", report)
        if sources.prospective is not None:
            later = validation_set(sources.prospective, "prospective", [*train, *external])
            if session is not None:
                evaluated = assess(session, later)
                subsequent = evaluated.probabilities
            else:
                subsequent = boosted(
                    descriptors,
                    [c.event for c in train],
                    feature_table(later, plan),
                    locked.chosen_seed,
                )
            future = record_evaluation(
                directory, train, later, subsequent, locked, plan, sources.encounters
            )
            if session is not None:
                future["localization"] = evaluated.localization
            gap = independent_difference(
                outcomes(later),
                subsequent,
                outcomes(external),
                wall,
                plan.analysis.replicates,
                plan.engineering.split_seed,
            )
            future["minus_external"] = gap.record()
            save_report(directory / "prospective.json", future)
    runtime.wait()


def compare_runs(root: Path, plan: Plan) -> Report:
    variants = {}
    cohort = None
    paired_labels = None
    rows = {}
    for path in sorted(root.glob("*/external.json")):
        data = read_report(path)
        protocol = read_report(path.parent / "protocol.json")
        locked = read_report(path.parent / "locked.json")
        if signature(locked) != data["lock_sha256"]:
            raise ValueError("External evaluation no longer matches its development lock")
        identity = (
            data["cohort_sha256"],
            protocol["development_sha256"],
            locked["partition_sha256"],
        )
        if cohort is None:
            cohort = identity
        elif cohort != identity:
            raise ValueError(
                "Comparisons require aligned development, fold and external records"
            )
        key = protocol["plan"]["name"]
        if key in variants:
            raise ValueError("Repeated comparison")
        if digest(path.parent / "external_paired.npz") != data["paired_sha256"]:
            raise ValueError("Paired external scores changed")
        with np.load(path.parent / "external_paired.npz", allow_pickle=False) as archive:
            labels = archive["labels"]
            if paired_labels is not None and not np.array_equal(labels, paired_labels):
                raise ValueError("Unpaired outcomes")
            paired_labels = labels
            variants[key] = archive["wall"]
        rows[key] = {
            "parameters": data["parameters"],
            "probe": data.get("site_probe"),
            "calibration": data["models"]["wall"]["calibration"],
        }
    if paired_labels is None:
        raise ValueError("No completed comparisons")
    report = contrast(
        paired_labels, variants, plan.analysis.replicates, plan.engineering.split_seed
    )
    report["details"] = rows
    save_report(root / "comparisons.json", report)
    return report
