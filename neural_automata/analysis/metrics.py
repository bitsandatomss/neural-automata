from __future__ import annotations

from typing import Any

import torch

from ..ca.base import CellularAutomaton
from ..ca.observables import activity, density, shannon_entropy, spacetime_lz_ratio


def predict_proba(model: torch.nn.Module, ca: CellularAutomaton, state: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
    height, width = state.shape[-2:]
    planes = ca.rule_planes(rules.to(state.device), height, width)
    return torch.sigmoid(model(state, planes))


def surrogate_rollout(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    initial: torch.Tensor,
    rules: torch.Tensor,
    steps: int,
    hard: bool = True,
) -> torch.Tensor:
    model.eval()
    frames = [initial]
    current = initial
    with torch.no_grad():
        for _ in range(steps):
            prob = predict_proba(model, ca, current, rules)
            current = (prob > 0.5).float() if hard else prob
            frames.append(current)
    return torch.stack(frames, dim=1)


def teacher_forced_accuracy(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    trajectory: torch.Tensor,
    rules: torch.Tensor,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for t in range(trajectory.shape[1] - 1):
            prob = predict_proba(model, ca, trajectory[:, t], rules)
            pred = (prob > 0.5).float()
            total += (pred == trajectory[:, t + 1]).float().mean().item()
            count += 1
    return total / max(1, count)


def rollout_metrics(
    exact: torch.Tensor,
    predicted: torch.Tensor,
    threshold: float = 0.95,
) -> dict[str, Any]:
    correct = (predicted == exact).float()
    cell = correct.mean(dim=(2, 3, 4))
    grid = correct.flatten(2).all(dim=2).float()
    cell_acc_t = cell.mean(dim=0).detach().cpu()
    grid_acc_t = grid.mean(dim=0).detach().cpu()
    steps = exact.shape[1] - 1

    horizons = []
    for sample in cell:
        below = torch.nonzero(sample[1:] < threshold, as_tuple=False)
        horizons.append(int(below[0].item()) + 1 if below.numel() else steps)
    horizons_t = torch.tensor(horizons, dtype=torch.float32)

    below_rule = torch.nonzero(cell_acc_t[1:] < threshold, as_tuple=False)
    rule_horizon = int(below_rule[0].item()) + 1 if below_rule.numel() else steps

    exact_density = density(exact)
    pred_density = density(predicted)
    exact_activity = activity(exact)
    pred_activity = activity(predicted)
    exact_entropy = shannon_entropy(exact)
    pred_entropy = shannon_entropy(predicted)
    exact_lz = spacetime_lz_ratio(exact)
    pred_lz = spacetime_lz_ratio(predicted)

    return {
        "mean_cell_accuracy": float(cell[:, 1:].mean().item()),
        "final_cell_accuracy": float(cell_acc_t[-1].item()),
        "final_grid_accuracy": float(grid_acc_t[-1].item()),
        "rollout_completion": float(grid[:, 1:].all(dim=1).float().mean().item()),
        "rule_predictability_horizon": rule_horizon,
        "mean_sample_horizon": float(horizons_t.mean().item()),
        "median_sample_horizon": float(horizons_t.median().item()),
        "density_mae": float((pred_density - exact_density).abs().mean().item()),
        "activity_mae": float((pred_activity - exact_activity).abs().mean().item()),
        "entropy_mae": float((pred_entropy - exact_entropy).abs().mean().item()),
        "lz_mae": float((pred_lz - exact_lz).abs().mean().item()),
        "cell_accuracy_curve": cell_acc_t.tolist(),
        "grid_accuracy_curve": grid_acc_t.tolist(),
        "sample_horizons": horizons,
    }


def evaluate_rule(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rule: torch.Tensor,
    states: torch.Tensor,
    steps: int,
    return_trajectories: bool = False,
) -> dict[str, Any]:
    batch = states.shape[0]
    if rule.dim() == 0 or rule.numel() == 1:
        rules = rule.reshape(1).expand(batch)
    else:
        rules = rule.reshape(1, -1).expand(batch, -1)
    rules = rules.to(states.device)
    with torch.no_grad():
        exact = ca.rollout(states, rules, steps)
    predicted = surrogate_rollout(model, ca, states, rules, steps)
    tf = teacher_forced_accuracy(model, ca, exact, rules)
    metrics = rollout_metrics(exact, predicted)
    metrics["teacher_forced_accuracy"] = tf
    metrics["compounding_gap"] = tf - metrics["mean_cell_accuracy"]
    if return_trajectories:
        metrics["exact"] = exact
        metrics["predicted"] = predicted
    return metrics
