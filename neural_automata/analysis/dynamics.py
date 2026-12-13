from __future__ import annotations

import numpy as np
import torch

from ..ca.base import CellularAutomaton
from ..utils.seeding import rng


def _flip_one(state: torch.Tensor) -> torch.Tensor:
    batch = state.shape[0]
    flat = state.reshape(batch, -1)
    positions = torch.randint(0, flat.shape[1], (batch,), device=state.device)
    flipped = flat.clone()
    flipped[torch.arange(batch, device=state.device), positions] = 1.0 - flipped[
        torch.arange(batch, device=state.device), positions
    ]
    return flipped.reshape_as(state)


def _distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a != b).float().mean(dim=tuple(range(2, a.dim())))


def damage_spread(
    ca: CellularAutomaton,
    rules: torch.Tensor,
    steps: int,
    n_trials: int = 16,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, float | list[float]]:
    device = torch.device(device)
    with rng(seed):
        state = ca.sample_states(n_trials, device, kind="random")
        perturbed = _flip_one(state)
    if rules.dim() == 1:
        batch_rules = rules.reshape(1).expand(n_trials) if rules.numel() == 1 else rules
    else:
        batch_rules = rules.reshape(1, -1).expand(n_trials, -1) if rules.shape[0] == 1 else rules
    with torch.no_grad():
        traj_a = ca.rollout(state, batch_rules, steps)
        traj_b = ca.rollout(perturbed, batch_rules, steps)
    distances = _distance(traj_a, traj_b).mean(dim=0).detach().cpu().numpy()
    growth = 0.0
    window = min(steps, 8)
    if window >= 2:
        xs = np.arange(1, window + 1, dtype=np.float64)
        ys = np.log(np.maximum(distances[1 : window + 1], 1e-6))
        if np.ptp(ys) > 1e-9:
            growth = float(np.polyfit(xs, ys, 1)[0])
    return {
        "damage_growth_rate": growth,
        "damage_final": float(distances[-1]),
        "damage_curve": distances.tolist(),
    }
