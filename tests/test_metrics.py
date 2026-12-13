import numpy as np
import torch

from neural_automata.analysis.complexity import fourier_metrics
from neural_automata.analysis.dynamics import damage_spread
from neural_automata.analysis.metrics import rollout_metrics
from neural_automata.ca import ElementaryCA, shannon_entropy, spacetime_lz_ratio


def test_fourier_constant_function():
    metrics = fourier_metrics(np.ones(8))
    assert metrics["average_sensitivity_fourier"] == 0.0
    assert metrics["fourier_effective_degree"] == 0.0
    assert metrics["fourier_junta_90"] == 0


def test_fourier_xor_three_inputs():
    values = np.array([(x ^ (x >> 1) ^ (x >> 2)) & 1 for x in range(8)], dtype=float)
    metrics = fourier_metrics(values)
    assert abs(metrics["average_sensitivity_fourier"] - 3.0) < 1e-9
    assert abs(metrics["normalized_average_sensitivity"] - 1.0) < 1e-9
    assert metrics["fourier_junta_90"] == 3
    assert abs(metrics["fourier_effective_degree"] - 3.0) < 1e-9


def test_fourier_single_coordinate():
    values = np.array([x & 1 for x in range(8)], dtype=float)
    metrics = fourier_metrics(values)
    assert abs(metrics["average_sensitivity_fourier"] - 1.0) < 1e-9
    assert abs(metrics["normalized_average_sensitivity"] - 1.0 / 3.0) < 1e-9
    assert metrics["fourier_junta_90"] == 1


def test_entropy_and_lz():
    zeros = torch.zeros(2, 8, 1, 1, 16)
    assert torch.allclose(shannon_entropy(zeros), torch.zeros(2))
    mixed = torch.zeros(1, 2, 1, 1, 16)
    mixed[0, 0, 0, 0, :8] = 1
    entropy = shannon_entropy(mixed)
    assert float(entropy[0]) > 0
    lz = spacetime_lz_ratio(mixed)
    assert float(lz[0]) > 0


def test_rollout_metrics_perfect_prediction():
    ca = ElementaryCA(length=16)
    state = torch.zeros(1, 1, 1, 16)
    state[0, 0, 0, 8] = 1
    trajectory = ca.rollout(state, torch.tensor([90]), 4)
    metrics = rollout_metrics(trajectory, trajectory)
    assert metrics["mean_cell_accuracy"] == 1.0
    assert metrics["rollout_completion"] == 1.0
    assert metrics["final_grid_accuracy"] == 1.0


def test_damage_spread_is_finite():
    ca = ElementaryCA(length=32)
    result = damage_spread(ca, torch.tensor([30]), steps=8, n_trials=4, seed=0)
    assert np.isfinite(result["damage_growth_rate"])
    assert 0.0 <= result["damage_final"] <= 1.0
    assert len(result["damage_curve"]) == 9
