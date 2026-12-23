"""Command-line interface: ``python -m hierarchical_private_prototype.cli --help``.

Sub-commands
------------
demo            synthetic smoke test (prepare, run, evaluate) for one config
run             run one config stage: prepare | run | evaluate
verify-theory   numerical checks of every formal statement
plots           matplotlib previews for a run directory
aggregate       mean / SD over seeds for a run directory
export          write the paper's CSV inputs from real_experiment runs
prepare-data    build a dataset manifest from locally provisioned sources (EC2)
extract         frozen-encoder feature extraction from a manifest (EC2, GPU)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .utils.io import load_config
from .utils.logging import configure, get_logger

log = get_logger("cli")
DEFAULT_OUT = Path("outputs")


def _config_name(path: Path) -> str:
    return path.stem


def cmd_run(args: argparse.Namespace) -> int:
    from .experiments.run_experiment import stage_evaluate, stage_prepare, stage_run

    cfg = load_config(args.config)
    if args.override:
        for item in args.override:
            key, value = item.split("=", 1)
            cfg[key] = json.loads(value)
    out = Path(args.out)
    if args.stage == "prepare":
        report = stage_prepare(cfg, out)
        log.info("prepare: %s", json.dumps(report)[:500])
    elif args.stage == "run":
        run_dir = stage_run(cfg, _config_name(Path(args.config)), out, args.run_id)
        print(run_dir)
    elif args.stage == "evaluate":
        if not args.run_dir:
            raise SystemExit("--run-dir is required for --stage evaluate")
        for path in stage_evaluate(Path(args.run_dir)):
            print(path)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .experiments.run_experiment import stage_evaluate, stage_prepare, stage_run

    cfg = load_config(args.config)
    if not cfg.get("data", {}).get("synthetic", False):
        raise SystemExit("demo only accepts synthetic configs")
    out = Path(args.out)
    stage_prepare(cfg, out)
    run_dir = stage_run(cfg, _config_name(Path(args.config)), out, args.run_id)
    stage_evaluate(run_dir)
    print(run_dir)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .experiments.verify_theory import verify

    results = verify(Path(args.out), quick=args.quick)
    failed = [n for n, r in results.items() if not r["passed"]]
    for name, result in results.items():
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'}")
    return 1 if failed else 0


def cmd_plots(args: argparse.Namespace) -> int:
    from .experiments.plot_previews import plot_run

    for path in plot_run(Path(args.input), Path(args.output)):
        print(path)
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    from .experiments.aggregate import aggregate_run

    for path in aggregate_run(Path(args.input)):
        print(path)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .experiments.export_paper_data import ExportRefused, export

    try:
        written = export([Path(p) for p in args.input], Path(args.paper_dir), args.encoder)
    except ExportRefused as exc:
        print(f"export refused: {exc}", file=sys.stderr)
        return 2
    if not written:
        print("no complete groups yet; the paper keeps its placeholders")
    for path in written:
        print(path)
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .data.adapters import CIFAR100Adapter, FGVCAircraftAdapter, ImageNetLTAdapter, INat2018Adapter

    adapter: INat2018Adapter | ImageNetLTAdapter | CIFAR100Adapter | FGVCAircraftAdapter
    if args.dataset == "inat2018":
        adapter = INat2018Adapter(args.root, args.train, args.val, args.species)
    elif args.dataset == "imagenet_lt":
        adapter = ImageNetLTAdapter(args.root, args.train, args.val, args.test, args.synsets)
    elif args.dataset == "fgvc_aircraft":
        adapter = FGVCAircraftAdapter(args.root, download=args.download)
    else:
        adapter = CIFAR100Adapter(args.root, Path(args.out) / "cifar100_pixels", download=args.download)
    manifest = adapter.build_manifest()
    path = manifest.save(Path(args.out))
    print(path, manifest.counts)
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .methods.feature_extraction import extract_features

    print(extract_features(Path(args.manifest), Path(args.out), args.encoder, args.revision, args.device,
                           args.batch_size, radius=args.radius, skip_existing=args.skip_existing))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hpp", description="Hierarchical Private Prototypes (ICML 2027 draft, M3)")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="synthetic smoke test")
    p.add_argument("--config", default="configs/synthetic_demo.yaml")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--run-id")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("run", help="run one stage of a config")
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=("prepare", "run", "evaluate"), default="run")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--run-id")
    p.add_argument("--run-dir")
    p.add_argument("--override", action="append", help="key=JSON value, e.g. datasets='[\"cifar100\"]'")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("verify-theory", help="numerical checks of the formal statements")
    p.add_argument("--out", default=str(DEFAULT_OUT / "theory_checks"))
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("plots", help="preview plots for a run directory")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_plots)

    p = sub.add_parser("aggregate", help="mean/SD over seeds for a run directory")
    p.add_argument("--input", required=True)
    p.set_defaults(func=cmd_aggregate)

    p = sub.add_parser("export", help="write the paper's CSV inputs (real_experiment only)")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--paper-dir", default="paper")
    p.add_argument("--encoder", default="clip")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("prepare-data", help="build a manifest from licensed local sources")
    p.add_argument("dataset", choices=("inat2018", "imagenet_lt", "cifar100", "fgvc_aircraft"))
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train")
    p.add_argument("--val")
    p.add_argument("--test")
    p.add_argument("--synsets")
    p.add_argument("--species", type=int, default=1024)
    p.add_argument("--download", action="store_true", help="CIFAR-100 and FGVC-Aircraft only; off by default")
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("extract", help="GPU feature extraction (requires .[gpu])")
    p.add_argument("manifest")
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", choices=("clip", "clip_laion2b", "clip_openai", "dinov2", "swag",
                                         "clip_vit_b16", "clip_openai_vit_b16", "dinov2_vit_b14", "swag_vit_b16"),
                   default="clip")
    p.add_argument("--revision", default="main")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=cmd_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
