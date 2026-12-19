import argparse
import logging
from pathlib import Path

from . import TITLE
from .ancillary import mask_summary, reader_panel, shift_audit, train_segmentation, wall_study
from .audit import reconcile
from .capacity import count_models
from .consortium import import_export
from .evidence import verify_package
from .experiment import Sources, compare_runs, run_study
from .figures import draw_history, draw_primary, draw_variants
from .intake import align_followup, collect, schema
from .preflight import inspect_study
from .schematics import draw_flow, draw_hierarchy
from .settings import Plan, load_plan
from .storage import save_report
from .tabulate import tables
from .timeline import reduce_history
from .training import execution


def study_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--development", type=Path, required=True, help="Site A index CSV")
    parser.add_argument("--external", type=Path, required=True, help="Site B index CSV")
    parser.add_argument("--prospective", type=Path, help="Scored surveillance index CSV")
    parser.add_argument(
        "--variant", default="triphasic", help="Name from protocol/comparisons.yaml"
    )


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wall_attention", description=TITLE)
    tasks = parser.add_subparsers(dest="task", required=True)
    train = tasks.add_parser(
        "study", help="Cross-validate, freeze thresholds and assess labelled cohorts"
    )
    study_paths(train)
    train.add_argument("--encounters", type=Path, help="Historical review CSV")
    train.add_argument("--root", type=Path, required=True)
    train.add_argument(
        "--set", action="append", default=[], help="Override a protocol field using key=value"
    )
    inspect = tasks.add_parser(
        "inspect", help="Check eligibility, folds, masks and volume uniqueness"
    )
    study_paths(inspect)
    inspect.add_argument("output", type=Path)
    cohort = tasks.add_parser(
        "cohorts", help="Link adjudicated index exams and audit the two-centre export"
    )
    cohort.add_argument("source", type=Path)
    cohort.add_argument("output", type=Path)
    cohort.add_argument(
        "--images", action="store_true", help="Prepare the selected three-phase CTA volumes"
    )
    intake = tasks.add_parser(
        "collect", help="Select first eligible exams and prepare sac crops"
    )
    intake.add_argument("cohort", choices=("development", "external", "prospective"))
    intake.add_argument("source", type=Path)
    intake.add_argument("output", type=Path)
    masks = tasks.add_parser("fit-masks", help="Run the development-only nnU-Net sequence")
    masks.add_argument("source", type=Path)
    history = tasks.add_parser(
        "timeline", help="Reconcile historical events and review intervals"
    )
    history.add_argument("roster", type=Path)
    history.add_argument("events", type=Path)
    history.add_argument("output", type=Path)
    export = tasks.add_parser("schema", help="Write registry fields")
    export.add_argument("output", type=Path)
    paired = {
        "serial": "Align follow-up examinations for a separate registration audit",
        "overlap": "Check segmentation agreement against independent masks",
        "localization": "Measure rollout proximity to annotated regions",
        "readers": "Compare paired reader arms",
        "uncertainty": "Check the supplied importance ratios and coverage",
    }
    for name, help_text in paired.items():
        task = tasks.add_parser(name, help=help_text)
        task.add_argument("source", type=Path)
        task.add_argument("output", type=Path)
    tasks.add_parser("integrity", help="Check files and claim locations against the manifest")
    capacity = tasks.add_parser(
        "capacity", help="Measure parameter counts and token allocations"
    )
    capacity.add_argument("output", type=Path)
    verify = tasks.add_parser(
        "reconcile", help="Recompute outcome statistics from saved validation arrays"
    )
    verify.add_argument("directory", type=Path)
    contrast = tasks.add_parser(
        "compare", help="Check paired comparisons and estimate interactions"
    )
    contrast.add_argument("root", type=Path)
    tabular = tasks.add_parser("tables", help="Write numerical tables for completed analyses")
    tabular.add_argument("root", type=Path)
    tabular.add_argument("output", type=Path)
    figures = tasks.add_parser("figure", help="Draw a panel from the study summaries")
    figures.add_argument(
        "panel", choices=("primary", "variants", "history", "flow", "hierarchy")
    )
    figures.add_argument("root", type=Path)
    figures.add_argument("output", type=Path)
    return parser


def research_run(args: argparse.Namespace, plan: Plan) -> None:
    sources = Sources(
        args.development, args.external, args.prospective, getattr(args, "encounters", None)
    )
    if args.task == "inspect":
        inspect_study(sources, plan, args.output)
    else:
        with execution(plan) as runtime:
            run_study(sources, plan, runtime, args.root)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = arguments().parse_args()
    task = args.task
    plan = load_plan(getattr(args, "variant", "triphasic"), tuple(getattr(args, "set", ())))
    if task in ("study", "inspect"):
        research_run(args, plan)
    elif task == "cohorts":
        imported = import_export(args.source, args.output, plan, args.images)
        for key, entry in imported["publication_comparison"].items():
            logging.info("%s aggregate comparison %s", key, entry["status"])
    elif task == "collect":
        collect(args.source, args.output, args.cohort, plan)
    elif task == "timeline":
        reduce_history(args.roster, args.events, args.output)
    elif task == "schema":
        save_report(args.output, schema())
    elif task == "serial":
        align_followup(args.source, args.output, plan)
    elif task == "fit-masks":
        train_segmentation(args.source)
    elif task == "overlap":
        mask_summary(args.source, args.output)
    elif task == "localization":
        wall_study(args.source, args.output, plan)
    elif task == "readers":
        reader_panel(args.source, args.output, plan)
    elif task == "uncertainty":
        shift_audit(args.source, args.output)
    elif task == "capacity":
        count_models(args.output)
    elif task == "integrity":
        findings = verify_package(Path(__file__).resolve().parents[2])
        logging.info("Package integrity %s", findings)
        if findings["integrity"] == "FAIL":
            raise SystemExit(1)
    elif task == "reconcile":
        result = reconcile(args.directory)
        if result["status"] != "PASS":
            raise SystemExit("Stored metrics do not match the validation arrays")
    elif task == "compare":
        compare_runs(args.root, plan)
    elif task == "tables":
        tables(args.root, args.output)
    elif task == "figure":
        draw = {
            "primary": draw_primary,
            "variants": draw_variants,
            "history": draw_history,
            "flow": draw_flow,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.panel == "hierarchy":
            draw_hierarchy(plan, args.output)
        else:
            draw[args.panel](args.root, args.output)


if __name__ == "__main__":
    main()
