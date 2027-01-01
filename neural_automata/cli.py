from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .analysis.atlas import build_atlas
from .analysis.plots import plot_atlas, plot_discovery, plot_hybrid
from .analysis.report import build_report
from .config import DemoConfig
from .context import build_context_atlas
from .demo import (
    build_ca,
    load_run,
    run_demo,
    run_discovery_for_run,
    run_hybrid_for_run,
    train_ensemble_for_run,
    train_context_main,
    train_main,
)
from .utils.device import device_report, resolve_device


def _apply(config: DemoConfig, args: argparse.Namespace) -> DemoConfig:
    for field in fields(DemoConfig):
        if hasattr(args, field.name):
            value = getattr(args, field.name)
            if value is not None:
                setattr(config, field.name, value)
    return config


def _base_config(args: argparse.Namespace, out_default: str) -> DemoConfig:
    config_path = getattr(args, "config", None)
    if config_path:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = DemoConfig.from_dict(json.load(handle))
    else:
        config = DemoConfig(out_dir=out_default)
    return _apply(config, args).resolved()


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", dest="out_dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast", action="store_true", default=None)
    parser.add_argument("--ca", choices=["eca", "life"], default=None)
    parser.add_argument("--mode", choices=["rule", "context"], default=None)
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--length", type=int, default=None)
    parser.add_argument("--rules-limit", type=int, default=None)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--unroll", type=int, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--eval-batch", type=int, default=None)
    parser.add_argument("--train-frac", type=float, default=None)
    parser.add_argument("--val-frac", type=float, default=None)
    parser.add_argument("--ensemble", type=int, default=None)
    parser.add_argument("--ensemble-steps", type=int, default=None)
    parser.add_argument("--ensemble-unroll", type=int, default=None)
    parser.add_argument("--hybrid-batch", type=int, default=None)
    parser.add_argument("--hybrid-steps", type=int, default=None)
    parser.add_argument("--surrogate-cost", type=float, default=None)
    parser.add_argument("--exact-cost", type=float, default=None)
    parser.add_argument("--discovery-steps", type=int, default=None)
    parser.add_argument("--discovery-ic", type=int, default=None)
    parser.add_argument("--discovery-top-k", type=int, default=None)
    parser.add_argument("--fitness", default=None)
    parser.add_argument("--no-plots", dest="plots", action="store_false", default=None)
    parser.add_argument("--no-checkpoints", dest="save_checkpoints", action="store_false", default=None)


def _run_dir(value: str) -> Path:
    path = Path(value)
    if not path.exists():
        raise SystemExit(f"run directory does not exist: {path}")
    return path


def command_demo(args: argparse.Namespace) -> None:
    config = _base_config(args, "artifacts/demo")
    run_demo(config, verbose=True)


def command_train(args: argparse.Namespace) -> None:
    config = _base_config(args, "artifacts/run")
    config.path.mkdir(parents=True, exist_ok=True)
    with open(config.path / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2)
    with open(config.path / "environment.json", "w", encoding="utf-8") as handle:
        json.dump(device_report(), handle, indent=2)
    device = resolve_device(config.device)
    ca = build_ca(config)
    if config.mode == "context":
        train_context_main(config, ca, device)
    else:
        train_main(config, ca, device)
    print(f"checkpoint: {config.path / 'checkpoints' / 'atlas_model.pt'}")


def command_atlas(args: argparse.Namespace) -> None:
    run_dir = _run_dir(args.run_dir)
    loaded = load_run(run_dir, device=resolve_device(args.device))
    config: DemoConfig = loaded["config"]
    if args.steps is not None:
        config.eval_steps = args.steps
    if args.eval_batch is not None:
        config.eval_batch = args.eval_batch
    if args.seed is not None:
        config.seed = args.seed
    split = loaded["split"]
    if config.mode == "context":
        atlas = build_context_atlas(
            loaded["model"],
            loaded["ca"],
            split["rules"],
            context=config.context,
            steps=config.eval_steps,
            n_eval=config.eval_batch,
            device=loaded["device"],
            out_dir=run_dir,
            split_ids=split["split_ids"],
            seed=config.seed + 11,
        )
    else:
        atlas = build_atlas(
            loaded["model"],
            loaded["ca"],
            split["rules"],
            steps=config.eval_steps,
            n_eval=config.eval_batch,
            device=loaded["device"],
            out_dir=run_dir,
            split_ids=split["split_ids"],
            seed=config.seed + 11,
        )
    if config.plots:
        plot_atlas(atlas, run_dir / "plots")
    build_report(run_dir)
    print(f"atlas: {run_dir / 'atlas.json'}")


def command_hybrid(args: argparse.Namespace) -> None:
    run_dir = _run_dir(args.run_dir)
    loaded = load_run(run_dir, device=resolve_device(args.device))
    config: DemoConfig = loaded["config"]
    if args.ensemble is not None:
        config.ensemble = args.ensemble
    if args.ensemble_steps is not None:
        config.ensemble_steps = args.ensemble_steps
    if args.hybrid_batch is not None:
        config.hybrid_batch = args.hybrid_batch
    if args.hybrid_steps is not None:
        config.hybrid_steps = args.hybrid_steps
    split = loaded["split"]
    models = loaded["ensemble"]
    if not models:
        models = train_ensemble_for_run(
            config,
            loaded["ca"],
            loaded["device"],
            split["train_rules"],
            split["val_rules"],
        )
    hybrid = run_hybrid_for_run(
        config, loaded["ca"], models, split["test_rules"], loaded["device"]
    )
    if config.plots:
        plot_hybrid(hybrid, run_dir / "plots")
    build_report(run_dir)
    print(f"hybrid: {run_dir / 'hybrid.json'}")


def command_discover(args: argparse.Namespace) -> None:
    run_dir = _run_dir(args.run_dir)
    loaded = load_run(run_dir, device=resolve_device(args.device))
    config: DemoConfig = loaded["config"]
    if args.fitness is not None:
        config.fitness = args.fitness
    if args.discovery_top_k is not None:
        config.discovery_top_k = args.discovery_top_k
    if args.discovery_steps is not None:
        config.discovery_steps = args.discovery_steps
    if args.discovery_ic is not None:
        config.discovery_ic = args.discovery_ic
    split = loaded["split"]
    discovery = run_discovery_for_run(
        config,
        loaded["ca"],
        loaded["model"],
        split["test_rules"],
        loaded["device"],
    )
    if config.plots:
        plot_discovery(discovery, run_dir / "plots")
    build_report(run_dir)
    print(f"discovery: {run_dir / 'discovery.json'}")


def command_report(args: argparse.Namespace) -> None:
    run_dir = _run_dir(args.run_dir)
    html_path, md_path = build_report(run_dir)
    print(f"report: {html_path}")
    print(f"markdown: {md_path}")


def command_doctor(_: argparse.Namespace) -> None:
    print(json.dumps(device_report(), indent=2))


def command_study(args: argparse.Namespace) -> None:
    from .analysis.study import run_study
    from .analysis.study_report import write_report

    source = _run_dir(args.run_dir)
    out = Path(args.out) if args.out else source / "study"
    run = load_run(source, device=resolve_device(args.device))
    data = run_study(run, out, steps=args.steps, repeats=args.repeats,
                     budgets=args.budgets, seed=args.seed)
    write_report(data, out)
    print(out / "index.html")


def command_evolve(args: argparse.Namespace) -> None:
    from .evolution import evolve
    from .analysis.evolution_report import write_report

    out = Path(args.out)
    data, audits = evolve(out, args.generations, args.batch, args.horizon, args.seed, args.resume)
    write_report(data, audits, out)
    for name, run in data.items():
        print(f"{name} | {len(run['history'])} generations | {len(run['archive'])} niches")
    print(out / "index.html")


def command_passage(args: argparse.Namespace) -> None:
    from .analysis.evolution_report import write_report
    from .evolution import save
    from .passage import passage

    source = Path(args.out)
    data = json.loads((source / "evolution.json").read_text(encoding="utf-8"))
    run = data[args.population]
    if not 0 <= args.specimen < len(run["rows"]):
        raise ValueError("Unknown specimen")
    r = run["rows"][args.specimen]
    result = passage(r["rule"], r["pattern"], run["settings"]["horizon"],
                     args.cycles, args.capacity, args.mutation, args.seed)
    path = source / f"passage-{args.population}-{args.specimen}-{args.seed}-{args.mutation}-{args.capacity}-{args.cycles}.json"
    save(path, result)
    write_report(data, json.loads((source / "edits.json").read_text(encoding="utf-8")), source)
    print(result["history"][-1])
    print(path)


def command_transfer(args: argparse.Namespace) -> None:
    from .transfer import run

    out = Path(args.out)
    run(args.source, out, args.worlds)
    print(out / "index.html")


def command_ecology(args: argparse.Namespace) -> None:
    from .ecology import run
    from .analysis.ecology_report import report

    out = Path(args.out)
    data = run(out, args.seeds, args.steps)
    report(data, out)
    print(out / "index.html")


def command_recovery(args: argparse.Namespace) -> None:
    from .recovery import run

    out = Path(args.out)
    run(out, args.budget)
    print(out / "recovery.md")


def command_benchmark(args: argparse.Namespace) -> None:
    from .discovery_lab import run
    from .analysis.discovery_report import report

    out = Path(args.out)
    data = run(out, args.seeds, args.budget, args.batch, args.horizon)
    report(data, out)
    print(out / "report.md")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-automata",
        description="Predictability-aware neural surrogates for cellular automata.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    transfer = subparsers.add_parser("transfer", help="test changes across inherited backgrounds")
    transfer.add_argument("--source", default="artifacts/ecology/ecology.json")
    transfer.add_argument("--out", default="evidence/transfer")
    transfer.add_argument("--worlds", type=int, default=16, help="paired environment seeds")
    transfer.set_defaults(func=command_transfer)

    ecology = subparsers.add_parser("ecology", help="run shared digital habitats and paired forecasts")
    ecology.add_argument("--out", default="artifacts/ecology")
    ecology.add_argument("--steps", type=int, default=800)
    ecology.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    ecology.set_defaults(func=command_ecology)

    recovery = subparsers.add_parser("recovery", help="test hidden-rule damage forecasts")
    recovery.add_argument("--out", default="artifacts/discovery_v2")
    recovery.add_argument("--budget", type=int, default=4)
    recovery.set_defaults(func=command_recovery)

    benchmark = subparsers.add_parser("benchmark", help="paired dynamics-guided discovery study")
    benchmark.add_argument("--out", default="artifacts/discovery_v2")
    benchmark.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    benchmark.add_argument("--budget", type=int, default=32)
    benchmark.add_argument("--batch", type=int, default=8)
    benchmark.add_argument("--horizon", type=int, default=12)
    benchmark.set_defaults(func=command_benchmark)

    passage = subparsers.add_parser("passage", help="follow isolated offspring under a fixed rule")
    passage.add_argument("--out", default="artifacts/alife")
    passage.add_argument("--population", choices=["guided", "uniform"], default="guided")
    passage.add_argument("--specimen", type=int, required=True)
    passage.add_argument("--cycles", type=int, default=30)
    passage.add_argument("--capacity", type=int, default=24)
    passage.add_argument("--mutation", type=float, default=0.25)
    passage.add_argument("--seed", type=int, default=42)
    passage.set_defaults(func=command_passage)

    evolve = subparsers.add_parser("evolve", help="search for replicating Life-like patterns")
    evolve.add_argument("--out", default="artifacts/alife")
    evolve.add_argument("--generations", type=int, default=20, help="additional generations")
    evolve.add_argument("--batch", type=int, default=12)
    evolve.add_argument("--horizon", type=int, default=16, help="maximum first-wave period")
    evolve.add_argument("--seed", type=int, default=42)
    evolve.add_argument("--resume", action="store_true", help="reuse saved batch, horizon and seed")
    evolve.set_defaults(func=command_evolve)

    study = subparsers.add_parser("study", help="benchmark inference under bounded oracle access")
    study.add_argument("--run-dir", required=True)
    study.add_argument("--out")
    study.add_argument("--device")
    study.add_argument("--steps", type=int, default=24)
    study.add_argument("--repeats", type=int, default=4)
    study.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4])
    study.add_argument("--seed", type=int, default=42)
    study.set_defaults(func=command_study)

    demo = subparsers.add_parser("demo", help="train, evaluate, discover, and report")
    _add_common(demo)
    demo.set_defaults(func=command_demo)

    train = subparsers.add_parser("train", help="train a surrogate on a rule pool")
    _add_common(train)
    train.set_defaults(func=command_train)

    atlas = subparsers.add_parser("atlas", help="evaluate an existing run on its rule pool")
    atlas.add_argument("--run-dir", required=True)
    atlas.add_argument("--device", default=None)
    atlas.add_argument("--steps", type=int, default=None)
    atlas.add_argument("--eval-batch", type=int, default=None)
    atlas.add_argument("--seed", type=int, default=None)
    atlas.set_defaults(func=command_atlas)

    hybrid = subparsers.add_parser("hybrid", help="train or load an ensemble and schedule oracle calls")
    hybrid.add_argument("--run-dir", required=True)
    hybrid.add_argument("--device", default=None)
    hybrid.add_argument("--ensemble", type=int, default=None)
    hybrid.add_argument("--ensemble-steps", type=int, default=None)
    hybrid.add_argument("--hybrid-batch", type=int, default=None)
    hybrid.add_argument("--hybrid-steps", type=int, default=None)
    hybrid.set_defaults(func=command_hybrid)

    discover = subparsers.add_parser("discover", help="search held-out rules with a surrogate")
    discover.add_argument("--run-dir", required=True)
    discover.add_argument("--device", default=None)
    discover.add_argument("--fitness", default=None)
    discover.add_argument("--discovery-top-k", type=int, default=None)
    discover.add_argument("--discovery-steps", type=int, default=None)
    discover.add_argument("--discovery-ic", type=int, default=None)
    discover.set_defaults(func=command_discover)

    report = subparsers.add_parser("report", help="rebuild the HTML and Markdown report")
    report.add_argument("--run-dir", required=True)
    report.set_defaults(func=command_report)

    doctor = subparsers.add_parser("doctor", help="show environment information")
    doctor.set_defaults(func=command_doctor)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
