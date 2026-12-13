from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from ..ca.base import CellularAutomaton
from ..models.ensemble import predict_stats
from .metrics import rollout_metrics


def ensemble_rollout(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    frames = [initial]
    current = initial
    height, width = initial.shape[-2:]
    with torch.no_grad():
        for _ in range(steps):
            planes = ca.rule_planes(rules, height, width)
            mean, _ = predict_stats(models, current, planes)
            current = (mean > 0.5).float()
            frames.append(current)
    return torch.stack(frames, dim=1)


def hybrid_rollout(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
    strategy: str = "threshold",
    threshold: float = 0.1,
    budget: float = 0.1,
    period: int = 4,
    surrogate_cost: float = 0.01,
    exact_cost: float = 1.0,
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    generator = torch.Generator(device=initial.device).manual_seed(seed)
    frames = [initial]
    current = initial
    exact_calls = 0
    surrogate_calls = 0
    exact_fractions: list[float] = []
    uncertainties: list[float] = []
    height, width = initial.shape[-2:]
    with torch.no_grad():
        for t in range(1, steps + 1):
            planes = ca.rule_planes(rules, height, width)
            mean, std = predict_stats(models, current, planes)
            uncertainty = std.mean(dim=(1, 2, 3))
            uncertainties.append(float(uncertainty.mean().item()))
            if strategy == "threshold":
                exact_mask = uncertainty > threshold
            elif strategy == "budget":
                k = max(1, int(round(budget * current.shape[0]))) if budget > 0 else 0
                if k >= current.shape[0]:
                    exact_mask = torch.ones(current.shape[0], dtype=torch.bool, device=current.device)
                elif k <= 0:
                    exact_mask = torch.zeros(current.shape[0], dtype=torch.bool, device=current.device)
                else:
                    top = torch.topk(uncertainty, k).indices
                    exact_mask = torch.zeros(current.shape[0], dtype=torch.bool, device=current.device)
                    exact_mask[top] = True
            elif strategy == "random":
                exact_mask = torch.rand(current.shape[0], generator=generator, device=current.device) < threshold
            elif strategy == "periodic":
                exact_mask = torch.full(
                    (current.shape[0],),
                    t % max(1, period) == 0,
                    dtype=torch.bool,
                    device=current.device,
                )
            elif strategy == "exact":
                exact_mask = torch.ones(current.shape[0], dtype=torch.bool, device=current.device)
            elif strategy == "surrogate":
                exact_mask = torch.zeros(current.shape[0], dtype=torch.bool, device=current.device)
            else:
                raise ValueError(f"unknown strategy: {strategy}")
            surrogate_next = (mean > 0.5).float()
            next_state = surrogate_next
            if exact_mask.any():
                exact_next = ca.step(current[exact_mask], rules[exact_mask])
                next_state = surrogate_next.clone()
                next_state[exact_mask] = exact_next
            exact_calls += int(exact_mask.sum().item())
            surrogate_calls += current.shape[0]
            exact_fractions.append(float(exact_mask.float().mean().item()))
            current = next_state
            frames.append(current)
    cost = exact_calls * exact_cost + surrogate_calls * surrogate_cost
    stats = {
        "cost": float(cost),
        "exact_calls": int(exact_calls),
        "surrogate_calls": int(surrogate_calls),
        "exact_fraction": float(np.mean(exact_fractions)) if exact_fractions else 0.0,
        "mean_uncertainty": float(np.mean(uncertainties)) if uncertainties else 0.0,
    }
    return torch.stack(frames, dim=1), stats


def uncertainty_diagnostics(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
) -> dict[str, Any]:
    height, width = initial.shape[-2:]
    with torch.no_grad():
        exact = ca.rollout(initial, rules, steps)
    uncertainties: list[float] = []
    errors: list[float] = []
    with torch.no_grad():
        for t in range(steps):
            planes = ca.rule_planes(rules, height, width)
            mean, std = predict_stats(models, exact[:, t], planes)
            pred = (mean > 0.5).float()
            uncertainty = std.mean(dim=(1, 2, 3))
            error = (pred != exact[:, t + 1]).float().mean(dim=(1, 2, 3))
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


def evaluate_hybrid(
    models: list[torch.nn.Module],
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
    device: torch.device | str,
    surrogate_cost: float = 0.01,
    exact_cost: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    device = torch.device(device)
    with torch.no_grad():
        exact = ca.rollout(initial, rules, steps)
    batch = initial.shape[0]
    exact_baseline = {
        "name": "exact",
        "cost": float(batch * steps * exact_cost),
        **rollout_metrics(exact, exact),
    }
    surrogate_frames = ensemble_rollout(models, ca, initial, rules, steps)
    surrogate_baseline = {
        "name": "surrogate",
        "cost": float(batch * steps * surrogate_cost),
        **rollout_metrics(exact, surrogate_frames),
    }

    thresholds = ([-1e-6] + np.linspace(0.0, 0.5, 15).tolist())
    threshold_curve = []
    for threshold in thresholds:
        frames, stats = hybrid_rollout(
            models,
            ca,
            initial,
            rules,
            steps,
            strategy="threshold",
            threshold=float(threshold),
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact, frames)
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
        frames, stats = hybrid_rollout(
            models,
            ca,
            initial,
            rules,
            steps,
            strategy="random",
            threshold=float(probability),
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact, frames)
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
        frames, stats = hybrid_rollout(
            models,
            ca,
            initial,
            rules,
            steps,
            strategy="periodic",
            period=period,
            surrogate_cost=surrogate_cost,
            exact_cost=exact_cost,
            seed=seed,
        )
        metrics = rollout_metrics(exact, frames)
        periodic_curve.append(
            {
                "period": period,
                **stats,
                "mean_cell_accuracy": metrics["mean_cell_accuracy"],
                "rollout_completion": metrics["rollout_completion"],
            }
        )

    diagnostics = uncertainty_diagnostics(models, ca, initial, rules, steps)
    diagnostics.pop("uncertainty", None)
    diagnostics.pop("error", None)
    return {
        "exact": exact_baseline,
        "surrogate": surrogate_baseline,
        "threshold_curve": threshold_curve,
        "random_curve": random_curve,
        "periodic_curve": periodic_curve,
        "uncertainty_error_spearman": diagnostics["uncertainty_error_spearman"],
    }
