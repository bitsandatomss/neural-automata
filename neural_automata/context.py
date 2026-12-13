from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .analysis.atlas import _jsonable, summarize_atlas
from .analysis.complexity import (
    eca_complexity,
    lifelike_complexity,
    wolfram_class,
    wolfram_class_proxy,
)
from .analysis.discovery import macro_fitness, rank_report
from .analysis.dynamics import damage_spread
from .analysis.metrics import rollout_metrics
from .ca.base import CellularAutomaton
from .ca.elementary import ElementaryCA
from .ca.observables import macro_summary
from .models.conv_surrogate import ConvSurrogate
from .models.ensemble import predict_stats
from .models.train import RulePool, save_checkpoint
from .utils.seeding import rng, seed_everything


def _rule_batch(rule: torch.Tensor, batch: int) -> torch.Tensor:
    if rule.dim() == 0 or rule.numel() == 1:
        return rule.reshape(1).expand(batch)
    return rule.reshape(1, -1).expand(batch, -1)


def context_rollout(
    model: torch.nn.Module,
    initial_context: torch.Tensor,
    steps: int,
    hard: bool = True,
) -> torch.Tensor:
    window = initial_context[:, :, 0]
    frames: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            prob = torch.sigmoid(model(window))
            nxt = (prob > 0.5).float() if hard else prob
            frames.append(nxt)
            window = torch.cat([window[:, 1:], nxt], dim=1)
    if not frames:
        return initial_context[:, :0]
    return torch.stack(frames, dim=1)


def context_teacher_forced(
    model: torch.nn.Module,
    trajectory: torch.Tensor,
    context: int,
) -> float:
    if trajectory.shape[1] <= context:
        return 0.0
    total = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for t in range(context - 1, trajectory.shape[1] - 1):
            window = trajectory[:, t - context + 1 : t + 1, 0]
            prob = torch.sigmoid(model(window))
            pred = (prob > 0.5).float()
            total += (pred == trajectory[:, t + 1]).float().mean().item()
            count += 1
    return total / max(1, count)


def context_metrics(
    model: torch.nn.Module,
    trajectory: torch.Tensor,
    context: int,
) -> dict[str, Any]:
    steps = trajectory.shape[1] - context
    if steps <= 0:
        return {
            "teacher_forced_accuracy": 0.0,
            "mean_cell_accuracy": 0.0,
            "final_cell_accuracy": 0.0,
            "final_grid_accuracy": 0.0,
            "rollout_completion": 0.0,
            "rule_predictability_horizon": 0,
            "compounding_gap": 0.0,
            "cell_accuracy_curve": [1.0],
            "grid_accuracy_curve": [1.0],
        }
    initial_context = trajectory[:, :context]
    predicted = context_rollout(model, initial_context, steps)
    exact_eval = trajectory[:, context - 1 :]
    predicted_eval = torch.cat([trajectory[:, context - 1 : context], predicted], dim=1)
    metrics = rollout_metrics(exact_eval, predicted_eval)
    tf = context_teacher_forced(model, trajectory, context)
    metrics["teacher_forced_accuracy"] = tf
    metrics["compounding_gap"] = tf - metrics["mean_cell_accuracy"]
    return metrics


def make_context_validation(
    ca: CellularAutomaton,
    batch_size: int,
    context: int,
    steps: int,
    device: torch.device,
    rules: torch.Tensor | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    with rng(seed):
        states = ca.sample_states(batch_size, device, kind="mixed")
        if rules is None:
            rule_batch = ca.sample_rules(batch_size, device)
        else:
            indices = torch.randint(0, len(rules), (batch_size,), device=rules.device)
            rule_batch = rules[indices].to(device)
        trajectory = ca.rollout(states, rule_batch, context + steps - 1)
    return trajectory, rule_batch


def train_context_surrogate(
    ca: CellularAutomaton,
    model: ConvSurrogate,
    steps: int,
    context: int,
    batch_size: int = 64,
    lr: float = 3e-4,
    unroll: int = 4,
    device: torch.device | str = "cpu",
    train_rules: torch.Tensor | None = None,
    val_rules: torch.Tensor | None = None,
    val_batch: int = 32,
    val_steps: int = 16,
    log_every: int = 100,
    eval_every: int = 250,
    grad_clip: float = 1.0,
    hard: bool = False,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    device = torch.device(device)
    seed_everything(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))
    pool = RulePool(ca, train_rules)
    val_trajectory, _ = make_context_validation(
        ca, val_batch, context, val_steps, device, rules=val_rules, seed=seed + 999
    )

    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: dict[str, Any] = {"loss": [], "val": []}

    for step in range(1, steps + 1):
        model.train()
        rules = pool.sample(batch_size, device)
        initial = ca.sample_states(batch_size, device, kind="mixed")
        trajectory = ca.rollout(initial, rules, context + unroll - 1)
        window = trajectory[:, :context, 0]
        loss = torch.zeros((), device=device)
        for t in range(unroll):
            logits = model(window)
            target = trajectory[:, context + t]
            loss = loss + F.binary_cross_entropy_with_logits(logits, target)
            prob = torch.sigmoid(logits)
            if hard:
                nxt = (prob > 0.5).float() + prob - prob.detach()
            else:
                nxt = prob
            window = torch.cat([window[:, 1:], nxt], dim=1)
        loss = loss / unroll
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        if step % log_every == 0 or step == 1:
            history["loss"].append((step, float(loss.item())))
            if verbose:
                print(f"step {step:5d} loss {loss.item():.5f}", flush=True)

        if step % eval_every == 0 or step == steps:
            model.eval()
            metrics = context_metrics(model, val_trajectory, context)
            tf = metrics["teacher_forced_accuracy"]
            score = tf + metrics["mean_cell_accuracy"] + 0.5 * metrics["rollout_completion"]
            entry = {
                "step": step,
                "teacher_forced_accuracy": tf,
                "mean_cell_accuracy": metrics["mean_cell_accuracy"],
                "completion": metrics["rollout_completion"],
                "score": score,
            }
            history["val"].append(entry)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(
                    f"  val tf {tf:.4f} rollout {metrics['mean_cell_accuracy']:.4f} "
                    f"completion {metrics['rollout_completion']:.4f}",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_score"] = best_score
    return history


def train_context_ensemble(
    ca: CellularAutomaton,
    context: int,
    model_config: dict[str, Any],
    n_models: int,
    steps: int,
    batch_size: int,
    lr: float,
    unroll: int,
    device: torch.device | str,
    train_rules: torch.Tensor | None = None,
    val_rules: torch.Tensor | None = None,
    bagging_fraction: float = 0.8,
    seed: int = 0,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> tuple[list[ConvSurrogate], list[dict[str, Any]]]:
    n_models = max(1, int(n_models))
    models: list[ConvSurrogate] = []
    histories: list[dict[str, Any]] = []
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    for index in range(n_models):
        model = ConvSurrogate(**model_config)
        subset = train_rules
        if train_rules is not None and bagging_fraction < 1.0:
            g = torch.Generator().manual_seed(seed + index * 7919)
            permutation = torch.randperm(len(train_rules), generator=g)
            keep = max(1, int(len(train_rules) * bagging_fraction))
            subset = train_rules[permutation[:keep]]
        history = train_context_surrogate(
            ca,
            model,
            steps=steps,
            context=context,
            batch_size=batch_size,
            lr=lr,
            unroll=unroll,
            device=device,
            train_rules=subset,
            val_rules=val_rules,
            seed=seed + index * 101,
            verbose=verbose,
        )
        models.append(model)
        histories.append(history)
        if out_path is not None:
            save_checkpoint(out_path / f"ensemble_{index}.pt", model, ca, {"seed": seed + index * 101})
    return models, histories


def context_evaluate_rule(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rule: torch.Tensor,
    states: torch.Tensor,
    context: int,
    steps: int,
    return_trajectories: bool = False,
) -> dict[str, Any]:
    batch = states.shape[0]
    rules = _rule_batch(rule, batch).to(states.device)
    with torch.no_grad():
        trajectory = ca.rollout(states, rules, context + steps - 1)
    metrics = context_metrics(model, trajectory, context)
    if return_trajectories:
        metrics["exact"] = trajectory
        metrics["predicted"] = context_rollout(
            model, trajectory[:, :context], steps
        )
    return metrics


def build_context_atlas(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rules: torch.Tensor,
    context: int,
    steps: int,
    n_eval: int,
    device: torch.device | str,
    out_dir: str | Path,
    split_ids: torch.Tensor | None = None,
    seed: int = 0,
    damage_trials: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with rng(seed):
        states = ca.sample_states(n_eval, device, kind="mixed")
    labels = ["train", "val", "test"]
    rows: list[dict[str, Any]] = []
    for index, rule in enumerate(rules):
        rule_input = rule.reshape(1) if ca.grid_dims == 1 else rule.reshape(1, -1)
        result = context_evaluate_rule(
            model, ca, rule_input, states, context, steps, return_trajectories=True
        )
        exact = result.pop("exact")
        result.pop("predicted")
        macro = macro_summary(exact)
        damage = damage_spread(
            ca,
            rule_input,
            steps=min(steps, 16),
            n_trials=damage_trials,
            seed=seed + index,
            device=device,
        )
        if isinstance(ca, ElementaryCA):
            rule_int = int(rule)
            rule_label = f"rule {rule_int}"
            complexity = eca_complexity(rule_int)
            proxy = wolfram_class_proxy(
                macro["final_density"],
                macro["mean_activity"],
                macro["spacetime_entropy"],
                macro["spacetime_lz_ratio"],
                float(damage["damage_growth_rate"]),
                complexity["normalized_average_sensitivity"],
            )
            cls, cls_source = wolfram_class(rule_int, proxy)
        else:
            rule_int = None
            rule_label = ca.rule_label(rule_input)[0]
            complexity = lifelike_complexity(rule.detach().cpu().numpy())
            cls, cls_source = None, "n/a"
        split = labels[int(split_ids[index])] if split_ids is not None else "eval"
        row = {
            "index": index,
            "rule": rule_int,
            "rule_label": rule_label,
            "split": split,
            **result,
            "final_density": macro["final_density"],
            "mean_density": macro["mean_density"],
            "mean_activity": macro["mean_activity"],
            "spacetime_entropy": macro["spacetime_entropy"],
            "spacetime_lz_ratio": macro["spacetime_lz_ratio"],
            "damage_growth_rate": float(damage["damage_growth_rate"]),
            "damage_final": float(damage["damage_final"]),
            "damage_curve": damage["damage_curve"],
            **complexity,
            "wolfram_class": cls,
            "wolfram_class_source": cls_source,
        }
        rows.append(row)
        if verbose and (index + 1) % 32 == 0:
            print(f"atlas {index + 1}/{len(rules)}", flush=True)

    summary = summarize_atlas(rows, split_ids)
    payload = {
        "ca": ca.config(),
        "mode": "context",
        "context": context,
        "steps": steps,
        "n_eval": n_eval,
        "seed": seed,
        "rows": rows,
        "summary": summary,
    }
    with open(out_dir / "atlas.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_jsonable)
    scalar_keys = [
        key
        for key, value in rows[0].items()
        if not isinstance(value, (list, dict)) and value is not None
    ]
    with open(out_dir / "atlas.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in scalar_keys})
    return payload


def context_ensemble_rollout(
    models: list[torch.nn.Module],
    initial_context: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    window = initial_context[:, :, 0]
    frames: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(steps):
            mean, _ = predict_stats(models, window, None)
            nxt = (mean > 0.5).float()
            frames.append(nxt)
            window = torch.cat([window[:, 1:], nxt], dim=1)
    if not frames:
        return initial_context[:, :0]
    return torch.stack(frames, dim=1)


def context_hybrid_rollout(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial_context: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
    strategy: str = "threshold",
    threshold: float = 0.1,
    budget: float = 0.1,
    period: int = 4,
    surrogate_cost: float = 0.01,
    exact_cost: float = 1.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    generator = torch.Generator(device=initial_context.device).manual_seed(seed)
    window = initial_context[:, :, 0]
    true_state = initial_context[:, -1]
    estimate_frames: list[torch.Tensor] = []
    true_frames: list[torch.Tensor] = []
    exact_calls = 0
    surrogate_calls = 0
    exact_fractions: list[float] = []
    uncertainties: list[float] = []
    with torch.no_grad():
        for t in range(1, steps + 1):
            mean, std = predict_stats(models, window, None)
            uncertainty = std.mean(dim=(1, 2, 3))
            uncertainties.append(float(uncertainty.mean().item()))
            if strategy == "threshold":
                exact_mask = uncertainty > threshold
            elif strategy == "budget":
                k = max(1, int(round(budget * window.shape[0]))) if budget > 0 else 0
                if k >= window.shape[0]:
                    exact_mask = torch.ones(window.shape[0], dtype=torch.bool, device=window.device)
                elif k <= 0:
                    exact_mask = torch.zeros(window.shape[0], dtype=torch.bool, device=window.device)
                else:
                    top = torch.topk(uncertainty, k).indices
                    exact_mask = torch.zeros(window.shape[0], dtype=torch.bool, device=window.device)
                    exact_mask[top] = True
            elif strategy == "random":
                exact_mask = torch.rand(window.shape[0], generator=generator, device=window.device) < threshold
            elif strategy == "periodic":
                exact_mask = torch.full(
                    (window.shape[0],),
                    t % max(1, period) == 0,
                    dtype=torch.bool,
                    device=window.device,
                )
            elif strategy == "exact":
                exact_mask = torch.ones(window.shape[0], dtype=torch.bool, device=window.device)
            elif strategy == "surrogate":
                exact_mask = torch.zeros(window.shape[0], dtype=torch.bool, device=window.device)
            else:
                raise ValueError(f"unknown strategy: {strategy}")
            surrogate_next = (mean > 0.5).float()
            true_next = ca.step(true_state, rules)
            next_state = surrogate_next.clone()
            if exact_mask.any():
                next_state[exact_mask] = true_next[exact_mask]
            exact_calls += int(exact_mask.sum().item())
            surrogate_calls += window.shape[0]
            exact_fractions.append(float(exact_mask.float().mean().item()))
            window = torch.cat([window[:, 1:], next_state], dim=1)
            estimate_frames.append(next_state)
            true_frames.append(true_next)
            true_state = true_next
    cost = exact_calls * exact_cost + surrogate_calls * surrogate_cost
    stats = {
        "cost": float(cost),
        "exact_calls": int(exact_calls),
        "surrogate_calls": int(surrogate_calls),
        "exact_fraction": float(np.mean(exact_fractions)) if exact_fractions else 0.0,
        "mean_uncertainty": float(np.mean(uncertainties)) if uncertainties else 0.0,
    }
    estimate = torch.stack(estimate_frames, dim=1) if estimate_frames else initial_context[:, :0]
    truth = torch.stack(true_frames, dim=1) if true_frames else initial_context[:, :0]
    return estimate, truth, stats


def context_uncertainty_diagnostics(
    models: list[torch.nn.Module],
    trajectory: torch.Tensor,
    context: int,
) -> dict[str, Any]:
    uncertainties: list[float] = []
    errors: list[float] = []
    with torch.no_grad():
        for t in range(context - 1, trajectory.shape[1] - 1):
            window = trajectory[:, t - context + 1 : t + 1, 0]
            mean, std = predict_stats(models, window, None)
            pred = (mean > 0.5).float()
            uncertainty = std.mean(dim=(1, 2, 3))
            error = (pred != trajectory[:, t + 1]).float().mean(dim=(1, 2, 3))
            uncertainties.extend(uncertainty.cpu().tolist())
            errors.extend(error.cpu().tolist())
    rho = None
    if len(uncertainties) >= 3 and np.ptp(uncertainties) > 1e-12 and np.ptp(errors) > 1e-12:
        rho = float(spearmanr(uncertainties, errors).statistic)
    return {
        "uncertainty_error_spearman": rho,
        "uncertainty": uncertainties,
        "error": errors,
    }


def _align_prediction(initial_context: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    return torch.cat([initial_context[:, -1:], prediction], dim=1)


def context_evaluate_hybrid(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    context: int,
    steps: int,
    device: torch.device | str,
    surrogate_cost: float = 0.01,
    exact_cost: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    device = torch.device(device)
    with torch.no_grad():
        trajectory = ca.rollout(initial, rules, context + steps - 1)
    initial_context = trajectory[:, :context]
    exact_eval = trajectory[:, context - 1 :]
    batch = initial.shape[0]

    exact_baseline = {
        "name": "exact",
        "cost": float(batch * steps * exact_cost),
        **rollout_metrics(exact_eval, exact_eval),
    }
    surrogate_frames = context_ensemble_rollout(models, initial_context, steps)
    surrogate_baseline = {
        "name": "surrogate",
        "cost": float(batch * steps * surrogate_cost),
        **rollout_metrics(exact_eval, _align_prediction(initial_context, surrogate_frames)),
    }

    thresholds = [-1e-6] + np.linspace(0.0, 0.5, 15).tolist()
    threshold_curve = []
    for threshold in thresholds:
        estimate, _, stats = context_hybrid_rollout(
            models,
            ca,
            initial_context,
            rules,
            steps,
            strategy="threshold",
            threshold=float(threshold),
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact_eval, _align_prediction(initial_context, estimate))
        threshold_curve.append(
            {
                "threshold": float(threshold),
                **stats,
                "mean_cell_accuracy": metrics["mean_cell_accuracy"],
                "final_cell_accuracy": metrics["final_cell_accuracy"],
                "final_grid_accuracy": metrics["final_grid_accuracy"],
                "rollout_completion": metrics["rollout_completion"],
            }
        )

    random_curve = []
    for probability in np.linspace(0.0, 1.0, 11).tolist():
        estimate, _, stats = context_hybrid_rollout(
            models,
            ca,
            initial_context,
            rules,
            steps,
            strategy="random",
            threshold=float(probability),
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact_eval, _align_prediction(initial_context, estimate))
        random_curve.append(
            {
                "probability": float(probability),
                **stats,
                "mean_cell_accuracy": metrics["mean_cell_accuracy"],
                "rollout_completion": metrics["rollout_completion"],
            }
        )

    periodic_curve = []
    for period in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
        estimate, _, stats = context_hybrid_rollout(
            models,
            ca,
            initial_context,
            rules,
            steps,
            strategy="periodic",
            period=period,
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact_eval, _align_prediction(initial_context, estimate))
        periodic_curve.append(
            {
                "period": period,
                **stats,
                "mean_cell_accuracy": metrics["mean_cell_accuracy"],
                "rollout_completion": metrics["rollout_completion"],
            }
        )

    diagnostics = context_uncertainty_diagnostics(models, trajectory, context)
    return {
        "exact": exact_baseline,
        "surrogate": surrogate_baseline,
        "threshold_curve": threshold_curve,
        "random_curve": random_curve,
        "periodic_curve": periodic_curve,
        "uncertainty_error_spearman": diagnostics["uncertainty_error_spearman"],
    }


def context_score_rules(
    model: torch.nn.Module | None,
    ca: CellularAutomaton,
    rules: torch.Tensor,
    context: int,
    steps: int,
    n_ic: int,
    device: torch.device | str,
    fitness: str,
    seed: int = 0,
    target: float = 0.5,
) -> list[float]:
    device = torch.device(device)
    with rng(seed):
        states = ca.sample_states(n_ic, device, kind="mixed")
    scores: list[float] = []
    for rule in rules:
        batch_rules = _rule_batch(rule, n_ic).to(device)
        with torch.no_grad():
            trajectory = ca.rollout(states, batch_rules, context + steps - 1)
        if model is None:
            scored = trajectory[:, context:]
        else:
            scored = context_rollout(model, trajectory[:, :context], steps)
        scores.append(macro_fitness(scored, fitness, target))
    return scores


def context_discovery_experiment(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    candidates: torch.Tensor,
    context: int,
    steps: int,
    n_ic: int,
    device: torch.device | str,
    top_k: int = 8,
    fitness: str = "entropy",
    target: float = 0.5,
    seed: int = 0,
    n_random_trials: int = 200,
) -> dict[str, Any]:
    device = torch.device(device)
    surrogate_scores = context_score_rules(
        model, ca, candidates, context, steps, n_ic, device, fitness, seed=seed, target=target
    )
    true_scores = context_score_rules(
        None, ca, candidates, context, steps, n_ic, device, fitness, seed=seed, target=target
    )
    return rank_report(
        ca,
        candidates,
        surrogate_scores,
        true_scores,
        top_k=top_k,
        fitness=fitness,
        target=target,
        seed=seed,
        n_random_trials=n_random_trials,
    )
