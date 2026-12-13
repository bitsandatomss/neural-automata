from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .analysis.atlas import build_atlas, make_rule_pool, split_rule_pool
from .analysis.discovery import discovery_experiment
from .analysis.hybrid import evaluate_hybrid
from .analysis.plots import (
    plot_atlas,
    plot_context_spacetime,
    plot_damage,
    plot_discovery,
    plot_hybrid,
    plot_horizons,
    plot_spacetime,
    plot_training,
)
from .analysis.report import build_report
from .ca.base import CellularAutomaton
from .ca.elementary import ElementaryCA
from .ca.lifelike import LifeLikeCA
from .config import DemoConfig
from .context import (
    build_context_atlas,
    context_discovery_experiment,
    context_evaluate_hybrid,
    train_context_ensemble,
    train_context_surrogate,
)
from .models.conv_surrogate import ConvSurrogate
from .models.train import (
    load_checkpoint,
    make_validation_batch,
    save_checkpoint,
    train_ensemble,
    train_surrogate,
)
from .utils.device import device_report, resolve_device


def build_ca(config: DemoConfig) -> CellularAutomaton:
    if config.ca == "eca":
        return ElementaryCA(length=config.length)
    if config.ca == "life":
        return LifeLikeCA(size=config.length)
    raise ValueError(f"unknown automaton: {config.ca}")


def model_config(ca: CellularAutomaton, config: DemoConfig) -> dict[str, Any]:
    return {
        "rule_dim": ca.rule_dim,
        "hidden": config.hidden,
        "depth": config.depth,
        "kernel": ca.kernel_size,
        "dropout": 0.0,
        "film": True,
        "in_channels": 1,
    }


def context_model_config(ca: CellularAutomaton, config: DemoConfig) -> dict[str, Any]:
    return {
        "rule_dim": 0,
        "hidden": config.hidden,
        "depth": config.depth,
        "kernel": ca.kernel_size,
        "dropout": 0.0,
        "film": False,
        "in_channels": config.context,
    }


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def train_main(
    config: DemoConfig,
    ca: CellularAutomaton,
    device: torch.device,
) -> tuple[ConvSurrogate, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    rules = make_rule_pool(ca, config.rules_limit, config.seed)
    train_rules, val_rules, test_rules, split_ids = split_rule_pool(
        rules, config.train_frac, config.val_frac, config.seed
    )
    model = ConvSurrogate(**model_config(ca, config))
    history = train_surrogate(
        ca,
        model,
        steps=config.train_steps,
        batch_size=config.batch_size,
        lr=config.lr,
        unroll=config.unroll,
        device=device,
        train_rules=train_rules,
        val_rules=val_rules,
        val_batch=max(8, config.eval_batch),
        val_steps=config.eval_steps,
        seed=config.seed,
    )
    checkpoint_dir = config.path / "checkpoints"
    if config.save_checkpoints:
        save_checkpoint(
            checkpoint_dir / "atlas_model.pt",
            model,
            ca,
            {
                "split_ids": split_ids,
                "train_rules": train_rules,
                "val_rules": val_rules,
                "test_rules": test_rules,
                "history": history,
            },
        )
        torch.save(
            {
                "rules": rules,
                "split_ids": split_ids,
                "train_rules": train_rules,
                "val_rules": val_rules,
                "test_rules": test_rules,
            },
            config.path / "split.pt",
        )
    _save_json(config.path / "training.json", {"history": history, "config": asdict(config)})
    return model, rules, split_ids, train_rules, val_rules, test_rules, history


def train_context_main(
    config: DemoConfig,
    ca: CellularAutomaton,
    device: torch.device,
) -> tuple[ConvSurrogate, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    rules = make_rule_pool(ca, config.rules_limit, config.seed)
    train_rules, val_rules, test_rules, split_ids = split_rule_pool(
        rules, config.train_frac, config.val_frac, config.seed
    )
    model = ConvSurrogate(**context_model_config(ca, config))
    history = train_context_surrogate(
        ca,
        model,
        steps=config.train_steps,
        context=config.context,
        batch_size=config.batch_size,
        lr=config.lr,
        unroll=config.unroll,
        device=device,
        train_rules=train_rules,
        val_rules=val_rules,
        val_batch=max(8, config.eval_batch),
        val_steps=config.eval_steps,
        seed=config.seed,
    )
    checkpoint_dir = config.path / "checkpoints"
    if config.save_checkpoints:
        save_checkpoint(
            checkpoint_dir / "atlas_model.pt",
            model,
            ca,
            {
                "mode": "context",
                "context": config.context,
                "split_ids": split_ids,
                "train_rules": train_rules,
                "val_rules": val_rules,
                "test_rules": test_rules,
                "history": history,
            },
        )
        torch.save(
            {
                "rules": rules,
                "split_ids": split_ids,
                "train_rules": train_rules,
                "val_rules": val_rules,
                "test_rules": test_rules,
            },
            config.path / "split.pt",
        )
    _save_json(config.path / "training.json", {"history": history, "config": asdict(config)})
    return model, rules, split_ids, train_rules, val_rules, test_rules, history


def train_ensemble_for_run(
    config: DemoConfig,
    ca: CellularAutomaton,
    device: torch.device,
    train_rules: torch.Tensor,
    val_rules: torch.Tensor,
) -> list[ConvSurrogate]:
    if config.mode == "context":
        models, histories = train_context_ensemble(
            ca,
            config.context,
            context_model_config(ca, config),
            n_models=config.ensemble,
            steps=config.ensemble_steps,
            batch_size=config.batch_size,
            lr=config.lr,
            unroll=config.ensemble_unroll,
            device=device,
            train_rules=train_rules,
            val_rules=val_rules,
            bagging_fraction=config.ensemble_bagging,
            seed=config.seed + 17,
            out_dir=config.path / "checkpoints" if config.save_checkpoints else None,
        )
        _save_json(config.path / "ensemble_training.json", {"histories": histories})
        return models
    models, histories = train_ensemble(
        ca,
        model_config(ca, config),
        n_models=config.ensemble,
        steps=config.ensemble_steps,
        batch_size=config.batch_size,
        lr=config.lr,
        unroll=config.ensemble_unroll,
        device=device,
        train_rules=train_rules,
        val_rules=val_rules,
        bagging_fraction=config.ensemble_bagging,
        seed=config.seed + 17,
        out_dir=config.path / "checkpoints" if config.save_checkpoints else None,
    )
    _save_json(config.path / "ensemble_training.json", {"histories": histories})
    return models


def run_hybrid_for_run(
    config: DemoConfig,
    ca: CellularAutomaton,
    models: list[ConvSurrogate],
    test_rules: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    candidates = test_rules if len(test_rules) else None
    states, rule_batch, _ = make_validation_batch(
        ca,
        config.hybrid_batch,
        config.hybrid_steps,
        device,
        rules=candidates,
        seed=config.seed + 1234,
    )
    if config.mode == "context":
        hybrid = context_evaluate_hybrid(
            models,
            ca,
            states,
            rule_batch,
            config.context,
            config.hybrid_steps,
            device=device,
            surrogate_cost=config.surrogate_cost,
            exact_cost=config.exact_cost,
            seed=config.seed + 99,
        )
    else:
        hybrid = evaluate_hybrid(
            models,
            ca,
            states,
            rule_batch,
            config.hybrid_steps,
            device=device,
            surrogate_cost=config.surrogate_cost,
            exact_cost=config.exact_cost,
            seed=config.seed + 99,
        )
    _save_json(config.path / "hybrid.json", hybrid)
    return hybrid


def run_discovery_for_run(
    config: DemoConfig,
    ca: CellularAutomaton,
    model: ConvSurrogate,
    test_rules: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    candidates = test_rules if len(test_rules) else make_rule_pool(ca, config.rules_limit, config.seed)
    if config.mode == "context":
        discovery = context_discovery_experiment(
            model,
            ca,
            candidates,
            context=config.context,
            steps=config.discovery_steps,
            n_ic=config.discovery_ic,
            device=device,
            top_k=config.discovery_top_k,
            fitness=config.fitness,
            seed=config.seed + 7,
        )
    else:
        discovery = discovery_experiment(
            model,
            ca,
            candidates,
            steps=config.discovery_steps,
            n_ic=config.discovery_ic,
            device=device,
            top_k=config.discovery_top_k,
            fitness=config.fitness,
            seed=config.seed + 7,
        )
    _save_json(config.path / "discovery.json", discovery)
    return discovery


def _best_hybrid_point(hybrid: dict[str, Any]) -> dict[str, Any]:
    exact_cost = hybrid["exact"]["cost"]
    affordable = [point for point in hybrid["threshold_curve"] if point["cost"] <= 0.5 * exact_cost]
    pool = affordable or hybrid["threshold_curve"]
    return max(pool, key=lambda point: point["rollout_completion"])


def _select_plot_rules(
    ca: CellularAutomaton,
    rules: torch.Tensor,
    atlas: dict[str, Any],
) -> tuple[list[torch.Tensor], list[str]]:
    rows = atlas["rows"]
    if isinstance(ca, ElementaryCA):
        wanted = ["rule 30", "rule 90", "rule 110", "rule 184"]
        chosen = [row for label in wanted for row in rows if row["rule_label"] == label]
    else:
        chosen = []
    if len(chosen) < 4:
        ranked = sorted(rows, key=lambda row: row["final_cell_accuracy"])
        extra = ranked[:2] + ranked[-2:]
        for row in extra:
            if row not in chosen:
                chosen.append(row)
    chosen = chosen[:4]
    tensors = []
    labels = []
    for row in chosen:
        rule = rules[row["index"]]
        tensors.append(rule.reshape(1) if ca.grid_dims == 1 else rule.reshape(1, -1))
        labels.append(row["rule_label"])
    return tensors, labels


def make_plots(
    config: DemoConfig,
    ca: CellularAutomaton,
    model: ConvSurrogate,
    rules: torch.Tensor,
    atlas: dict[str, Any],
    hybrid: dict[str, Any],
    discovery: dict[str, Any],
    history: dict[str, Any],
    device: torch.device,
) -> None:
    if not config.plots:
        return
    plots_dir = config.path / "plots"
    plot_atlas(atlas, plots_dir)
    plot_horizons(atlas, plots_dir)
    plot_damage(atlas, plots_dir)
    plot_hybrid(hybrid, plots_dir)
    plot_discovery(discovery, plots_dir)
    plot_training(history, plots_dir)
    rule_tensors, labels = _select_plot_rules(ca, rules, atlas)
    if rule_tensors:
        if config.mode == "context":
            plot_context_spacetime(
                model,
                ca,
                rule_tensors,
                labels,
                context=config.context,
                steps=config.eval_steps,
                device=device,
                out_dir=plots_dir,
                seed=config.seed + 3,
            )
        else:
            plot_spacetime(
                model,
                ca,
                rule_tensors,
                labels,
                steps=config.eval_steps,
                device=device,
                out_dir=plots_dir,
                seed=config.seed + 3,
            )


def run_demo(config: DemoConfig, verbose: bool = True) -> dict[str, Any]:
    config = config.resolved()
    device = resolve_device(config.device)
    config.path.mkdir(parents=True, exist_ok=True)
    _save_json(config.path / "config.json", config.to_dict())
    _save_json(config.path / "environment.json", device_report())
    if verbose:
        print(
            f"device: {device} | ca: {config.ca} | mode: {config.mode} | out: {config.path}",
            flush=True,
        )

    ca = build_ca(config)
    if config.mode == "context":
        model, rules, split_ids, train_rules, val_rules, test_rules, history = train_context_main(
            config, ca, device
        )
    else:
        model, rules, split_ids, train_rules, val_rules, test_rules, history = train_main(
            config, ca, device
        )
    if verbose:
        print(
            f"rules: {len(rules)} total | {len(train_rules)} train | "
            f"{len(val_rules)} val | {len(test_rules)} test",
            flush=True,
        )

    if config.mode == "context":
        atlas = build_context_atlas(
            model,
            ca,
            rules,
            context=config.context,
            steps=config.eval_steps,
            n_eval=config.eval_batch,
            device=device,
            out_dir=config.path,
            split_ids=split_ids,
            seed=config.seed + 11,
            verbose=verbose,
        )
    else:
        atlas = build_atlas(
            model,
            ca,
            rules,
            steps=config.eval_steps,
            n_eval=config.eval_batch,
            device=device,
            out_dir=config.path,
            split_ids=split_ids,
            seed=config.seed + 11,
            verbose=verbose,
        )
    if verbose:
        summary = atlas["summary"]["all"]
        print(
            f"atlas: tf {summary['teacher_forced_accuracy']['mean']:.3f} | "
            f"rollout {summary['mean_cell_accuracy']['mean']:.3f} | "
            f"completion {summary['rollout_completion']['mean']:.3f}",
            flush=True,
        )

    ensemble = train_ensemble_for_run(config, ca, device, train_rules, val_rules)
    hybrid = run_hybrid_for_run(config, ca, ensemble, test_rules, device)
    discovery = run_discovery_for_run(config, ca, model, test_rules, device)
    if verbose:
        best = _best_hybrid_point(hybrid)
        print(
            f"hybrid: best completion {best['rollout_completion']:.3f} at cost {best['cost']:.1f} "
            f"(exact {hybrid['exact']['cost']:.1f})",
            flush=True,
        )
        print(
            f"discovery: precision@{discovery['top_k']} {discovery['precision_at_k']:.3f} "
            f"(random {discovery['random_precision_mean']:.3f})",
            flush=True,
        )

    make_plots(config, ca, model, rules, atlas, hybrid, discovery, history, device)
    summary = {
        "config": config.to_dict(),
        "environment": device_report(),
        "counts": {
            "rules": len(rules),
            "train": len(train_rules),
            "val": len(val_rules),
            "test": len(test_rules),
        },
        "atlas": atlas["summary"],
        "hybrid": {
            "exact": hybrid["exact"],
            "surrogate": hybrid["surrogate"],
            "best_threshold_point": _best_hybrid_point(hybrid),
            "uncertainty_error_spearman": hybrid["uncertainty_error_spearman"],
        },
        "discovery": {
            key: value
            for key, value in discovery.items()
            if key not in {"surrogate_scores", "true_scores", "labels", "selected"}
        },
    }
    _save_json(config.path / "summary.json", summary)
    build_report(config.path)
    if verbose:
        print(f"report: {config.path / 'report.html'}", flush=True)
    return summary


def load_run(run_dir: str | Path, device: torch.device | None = None) -> dict[str, Any]:
    run_path = Path(run_dir)
    config_data = _load_json(run_path / "config.json")
    if config_data is None:
        raise FileNotFoundError(f"missing config.json in {run_path}")
    config = DemoConfig.from_dict(config_data)
    if device is None:
        device = resolve_device(config.device)
    ca = build_ca(config)
    split = torch.load(run_path / "split.pt", map_location="cpu", weights_only=False)
    model, _, payload = load_checkpoint(run_path / "checkpoints" / "atlas_model.pt", device=device)
    ensemble_paths = sorted((run_path / "checkpoints").glob("ensemble_*.pt"))
    ensemble = [load_checkpoint(path, device=device)[0] for path in ensemble_paths]
    training = _load_json(run_path / "training.json") or {}
    return {
        "config": config,
        "device": device,
        "ca": ca,
        "model": model,
        "ensemble": ensemble,
        "payload": payload,
        "split": split,
        "training": training,
    }
