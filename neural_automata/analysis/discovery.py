from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from ..ca.base import CellularAutomaton
from ..ca.observables import (
    activity,
    density,
    shannon_entropy,
    spacetime_lz_ratio,
    structure_metrics,
)
from ..utils.seeding import rng
from .metrics import surrogate_rollout


def macro_fitness(trajectory: torch.Tensor, name: str = "entropy", target: float = 0.5) -> float:
    if name == "entropy":
        return float(shannon_entropy(trajectory).mean().item())
    if name == "lz":
        return float(spacetime_lz_ratio(trajectory).mean().item())
    if name == "activity":
        return float(activity(trajectory)[:, 1:].mean().item())
    if name == "density_target":
        final = density(trajectory)[:, -1]
        return float(-(final - target).abs().mean().item())
    if name == "complexity":
        entropy = float(shannon_entropy(trajectory).mean().item())
        lz = float(spacetime_lz_ratio(trajectory).mean().item())
        act = float(activity(trajectory)[:, 1:].mean().item())
        final = density(trajectory)[:, -1]
        balance = float(1.0 - (final - target).abs().mean().item())
        return float(entropy * lz * act * balance)
    if name == "structure":
        metrics = structure_metrics(trajectory)
        return float(
            metrics["components"].mean()
            + 0.01 * metrics["largest"].mean()
            - 0.001 * metrics["live"].mean()
        )
    raise ValueError(f"unknown fitness: {name}")


def _rule_batch(rule: torch.Tensor, batch: int) -> torch.Tensor:
    if rule.dim() == 0 or rule.numel() == 1:
        return rule.reshape(1).expand(batch)
    return rule.reshape(1, -1).expand(batch, -1)


def score_rules(
    model: torch.nn.Module | None,
    ca: CellularAutomaton,
    rules: torch.Tensor,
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
        if model is None:
            with torch.no_grad():
                trajectory = ca.rollout(states, batch_rules, steps)
        else:
            trajectory = surrogate_rollout(model, ca, states, batch_rules, steps)
        scores.append(macro_fitness(trajectory, fitness, target))
    return scores


def rank_report(
    ca: CellularAutomaton,
    candidates: torch.Tensor,
    surrogate_scores: list[float],
    true_scores: list[float],
    top_k: int = 8,
    fitness: str = "entropy",
    target: float = 0.5,
    seed: int = 0,
    n_random_trials: int = 200,
) -> dict[str, Any]:
    top_k = max(1, min(top_k, len(candidates)))
    surrogate_array = np.asarray(surrogate_scores, dtype=np.float64)
    true_array = np.asarray(true_scores, dtype=np.float64)
    surrogate_order = np.argsort(surrogate_array)[::-1]
    true_order = np.argsort(true_array)[::-1]
    selected = surrogate_order[:top_k]
    true_top = set(true_order[:top_k].tolist())
    selected_set = set(selected.tolist())
    precision = len(true_top & selected_set) / top_k
    recall = len(true_top & selected_set) / top_k
    best_true = float(true_array[true_order[0]])
    selected_best = float(true_array[selected].max())
    regret = float(best_true - selected_best)
    rho = None
    if len(candidates) >= 3 and np.ptp(surrogate_array) > 1e-12 and np.ptp(true_array) > 1e-12:
        rho = float(spearmanr(surrogate_array, true_array).statistic)

    generator = np.random.default_rng(seed)
    random_precision = []
    random_recall = []
    random_regret = []
    for _ in range(n_random_trials):
        pick = generator.choice(len(candidates), size=top_k, replace=False)
        pick_set = set(pick.tolist())
        random_precision.append(len(true_top & pick_set) / top_k)
        random_recall.append(len(true_top & pick_set) / top_k)
        random_regret.append(best_true - float(true_array[pick].max()))

    labels = ca.rule_label(candidates)
    selected_rows = [
        {
            "index": int(i),
            "rule": labels[int(i)],
            "surrogate_score": float(surrogate_array[int(i)]),
            "true_score": float(true_array[int(i)]),
        }
        for i in selected
    ]
    return {
        "fitness": fitness,
        "target": target,
        "top_k": top_k,
        "n_candidates": int(len(candidates)),
        "oracle_calls_surrogate_guided": top_k,
        "oracle_calls_exhaustive": int(len(candidates)),
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
        "regret": float(regret),
        "spearman_surrogate_true": rho,
        "random_precision_mean": float(np.mean(random_precision)),
        "random_precision_std": float(np.std(random_precision)),
        "random_recall_mean": float(np.mean(random_recall)),
        "random_recall_std": float(np.std(random_recall)),
        "random_regret_mean": float(np.mean(random_regret)),
        "random_regret_std": float(np.std(random_regret)),
        "selected": selected_rows,
        "surrogate_scores": surrogate_scores,
        "true_scores": true_scores,
        "labels": labels,
    }


def discovery_experiment(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    candidates: torch.Tensor,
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
    surrogate_scores = score_rules(
        model, ca, candidates, steps, n_ic, device, fitness, seed=seed, target=target
    )
    true_scores = score_rules(
        None, ca, candidates, steps, n_ic, device, fitness, seed=seed, target=target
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
