"""Learn conditional local transitions and direct population forecasts from queried runs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import correlate

from ..alife import KERNEL, bits, matrix, inspect_waves


def inputs(pair):
    rule, shape = pair
    x = matrix(shape)
    histogram = np.bincount(
        correlate(np.pad(x, 1), KERNEL, mode="constant").ravel(), minlength=18
    )
    return np.r_[2 * bits(rule).astype(float) - 1, np.log1p(histogram)]


class Dynamics(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.transition = nn.Linear(18, 18)
        self.macro = nn.Sequential(nn.Linear(36, 48), nn.SiLU(), nn.Linear(48, steps))

    def forward(self, x):
        return self.transition(x[:, :18]), self.macro(x)


def fit(observations, seed, members=3, epochs=80):
    """Supervise a transition only if the local input was seen in a real trajectory."""
    x, labels, population = (
        torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*observations)
    )
    models = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for _ in range(members):
            model = Dynamics(population.size(1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.04)
            idx = torch.randint(len(x), (len(x),))
            y = labels[idx]
            mask = y >= 0
            for _ in range(epochs):
                local, macro = model(x[idx])
                loss = F.binary_cross_entropy_with_logits(local[mask], y[mask])
                loss += F.mse_loss(macro, torch.log1p(population[idx]))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            models.append(model.eval())
    return models


@torch.no_grad()
def predict(models, pairs):
    x = torch.tensor(np.stack([inputs(p) for p in pairs]), dtype=torch.float32)
    local, macro = zip(*(model(x) for model in models))
    probs = torch.stack(local).sigmoid().numpy()
    return probs.mean(0), probs.std(0), torch.stack(macro).mean(0).clamp_min(0).numpy()


def trajectory(shape, lut, steps):
    # Work only inside the growing light cone. The outer margin is always zero.
    a = matrix(shape)
    state = np.pad(a, steps + 1)
    yield state, None
    for t in range(1, steps + 1):
        edge = steps + 1 - t
        window = np.s_[edge:-edge, edge:-edge]
        index = correlate(state[window], KERNEL, mode="constant")
        state[window] = lut[index]
        yield state, index


def forecast(shape, probs, spread, horizon):
    table = (probs > 0.5).astype(np.uint8)
    table[0] = 0
    frames = []
    visited = np.zeros(18, dtype=bool)
    for state, index in trajectory(shape, table, 2 * horizon):
        if index is not None:
            visited[index] = True
        frames.append((state.copy(), index))
    result = inspect_waves(frames, table, horizon)
    risk = float(spread[visited].max())
    return result, risk, np.stack([a for a, _ in frames[1:]])
