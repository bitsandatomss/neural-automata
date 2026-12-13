from __future__ import annotations

import numpy as np
from scipy.linalg import hadamard

KNOWN_WOLFRAM = {
    0: 1,
    30: 3,
    90: 3,
    110: 4,
    150: 3,
    184: 2,
    250: 2,
    255: 1,
}


def fourier_metrics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    order = int(round(np.log2(n)))
    if 1 << order != n:
        raise ValueError("length must be a power of two")
    transform = hadamard(n).astype(np.float64)
    signed = 1.0 - 2.0 * values
    coefficients = transform @ signed / n
    degrees = np.array([int(i).bit_count() for i in range(n)])
    weights = np.zeros(order + 1)
    for degree in range(order + 1):
        weights[degree] = float((coefficients[degrees == degree] ** 2).sum())
    total = float(weights.sum())
    normalized = weights / total if total > 1e-12 else np.zeros_like(weights)
    cumulative = np.cumsum(normalized)

    def junta(threshold: float) -> int:
        if total <= 1e-12:
            return 0
        return int(np.searchsorted(cumulative, threshold, side="left"))

    effective_degree = float(sum(d * normalized[d] for d in range(order + 1)))
    high_degree_weight = float(sum(normalized[d] for d in range(2, order + 1)))
    avg_sensitivity = float(sum(d * weights[d] for d in range(order + 1)))
    normalized_sensitivity = avg_sensitivity / order if order else 0.0
    return {
        "fourier_effective_degree": effective_degree,
        "fourier_high_degree_fraction": high_degree_weight,
        "fourier_junta_50": junta(0.50),
        "fourier_junta_90": junta(0.90),
        "fourier_junta_99": junta(0.99),
        "fourier_total_weight": total,
        "average_sensitivity_fourier": avg_sensitivity,
        "normalized_average_sensitivity": normalized_sensitivity,
    }


def eca_transition_table(rule: int) -> np.ndarray:
    return np.array([(int(rule) >> i) & 1 for i in range(8)], dtype=np.float64)


def eca_complexity(rule: int) -> dict[str, float]:
    return fourier_metrics(eca_transition_table(rule))


def lifelike_transition_table(bits: np.ndarray | list[float]) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.float64).reshape(-1)
    birth = bits[:9] > 0.5
    survive = bits[9:] > 0.5
    values = np.zeros(512, dtype=np.float64)
    for pattern in range(512):
        center = pattern & 1
        count = int(pattern >> 1).bit_count()
        values[pattern] = survive[count] if center else birth[count]
    return values


def lifelike_complexity(bits: np.ndarray | list[float]) -> dict[str, float]:
    return fourier_metrics(lifelike_transition_table(bits))


def wolfram_class_proxy(
    final_density: float,
    mean_activity: float,
    entropy: float,
    lz_ratio: float,
    damage_growth_rate: float,
    sensitivity: float,
) -> int:
    if mean_activity < 0.01 or (entropy < 0.15 and (final_density < 0.02 or final_density > 0.98)):
        return 1
    if lz_ratio < 0.38 and entropy < 0.65 and damage_growth_rate < 0.02:
        return 2
    if entropy > 0.85 and (damage_growth_rate > 0.05 or sensitivity > 0.45):
        return 3
    return 4


def wolfram_class(rule: int, proxy: int) -> tuple[int, str]:
    if rule in KNOWN_WOLFRAM:
        return KNOWN_WOLFRAM[rule], "known"
    return proxy, "heuristic"
