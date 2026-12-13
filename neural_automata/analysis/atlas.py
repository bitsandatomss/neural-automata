from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from ..ca.base import CellularAutomaton
from ..ca.elementary import ElementaryCA
from ..ca.lifelike import LifeLikeCA
from ..ca.observables import macro_summary
from ..utils.seeding import rng
from .complexity import (
    eca_complexity,
    lifelike_complexity,
    wolfram_class,
    wolfram_class_proxy,
)
from .dynamics import damage_spread
from .metrics import evaluate_rule

PREDICTORS = [
    "normalized_average_sensitivity",
    "fourier_high_degree_fraction",
    "fourier_effective_degree",
    "fourier_junta_90",
    "damage_growth_rate",
    "spacetime_lz_ratio",
    "spacetime_entropy",
]

TARGETS = [
    "teacher_forced_accuracy",
    "mean_cell_accuracy",
    "final_cell_accuracy",
    "final_grid_accuracy",
    "rollout_completion",
    "rule_predictability_horizon",
]


def make_rule_pool(ca: CellularAutomaton, limit: int | None = None, seed: int = 0) -> torch.Tensor:
    if isinstance(ca, ElementaryCA):
        rules = torch.arange(256, dtype=torch.long)
        if limit is not None and limit < len(rules):
            generator = torch.Generator().manual_seed(seed)
            subset = torch.randperm(len(rules), generator=generator)[:limit].sort().values
            rules = rules[subset]
        return rules
    if isinstance(ca, LifeLikeCA):
        count = 512 if limit is None else limit
        with rng(seed):
            return ca.sample_rules(count, torch.device("cpu"))
    raise ValueError(f"unsupported automaton: {ca.name}")


def split_rule_pool(
    rules: torch.Tensor,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(rules)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n, generator=generator)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    train_idx = permutation[:n_train]
    val_idx = permutation[n_train : n_train + n_val]
    test_idx = permutation[n_train + n_val :]
    split_ids = torch.full((n,), 2, dtype=torch.long)
    split_ids[train_idx] = 0
    split_ids[val_idx] = 1
    return rules[train_idx], rules[val_idx], rules[test_idx], split_ids


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _spearman(x: list[float], y: list[float]) -> dict[str, float] | None:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.ptp(a[mask]) < 1e-12 or np.ptp(b[mask]) < 1e-12:
        return None
    rho, p = spearmanr(a[mask], b[mask])
    return {"rho": float(rho), "p": float(p), "n": int(mask.sum())}


def _group_summary(rows: list[dict[str, Any]], targets: list[str] | None = None) -> dict[str, Any]:
    targets = targets or TARGETS
    summary: dict[str, Any] = {"n": len(rows)}
    for key in [
        "teacher_forced_accuracy",
        "mean_cell_accuracy",
        "final_cell_accuracy",
        "final_grid_accuracy",
        "rollout_completion",
        "rule_predictability_horizon",
        "density_mae",
        "spacetime_entropy",
        "spacetime_lz_ratio",
        "average_sensitivity_fourier",
        "normalized_average_sensitivity",
        "fourier_high_degree_fraction",
        "fourier_effective_degree",
        "damage_growth_rate",
    ]:
        values = [row[key] for row in rows if key in row and row[key] is not None]
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    correlations: dict[str, Any] = {}
    if rows:
        for predictor in PREDICTORS:
            correlations[predictor] = {}
            for target in targets:
                if predictor in rows[0] and target in rows[0]:
                    result = _spearman(
                        [row.get(predictor) for row in rows],
                        [row.get(target) for row in rows],
                    )
                    correlations[predictor][target] = result
    summary["correlations"] = correlations
    return summary


def summarize_atlas(rows: list[dict[str, Any]], split_ids: torch.Tensor | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {"all": _group_summary(rows)}
    if split_ids is not None:
        labels = ["train", "val", "test"]
        for index, label in enumerate(labels):
            group = [row for row in rows if row["split"] == label]
            if group:
                summary[label] = _group_summary(group)
    classes: dict[str, Any] = {}
    for cls in sorted({row.get("wolfram_class") for row in rows if row.get("wolfram_class") is not None}):
        group = [row for row in rows if row.get("wolfram_class") == cls]
        classes[str(cls)] = {
            "n": len(group),
            "teacher_forced_accuracy": float(np.mean([r["teacher_forced_accuracy"] for r in group])),
            "mean_cell_accuracy": float(np.mean([r["mean_cell_accuracy"] for r in group])),
            "rollout_completion": float(np.mean([r["rollout_completion"] for r in group])),
        }
    summary["by_class"] = classes
    ranked = sorted(rows, key=lambda r: r["final_cell_accuracy"], reverse=True)
    summary["best_rules"] = [
        {
            "rule": r["rule_label"],
            "final_cell_accuracy": r["final_cell_accuracy"],
            "completion": r["rollout_completion"],
            "entropy": r["spacetime_entropy"],
        }
        for r in ranked[:8]
    ]
    summary["worst_rules"] = [
        {
            "rule": r["rule_label"],
            "final_cell_accuracy": r["final_cell_accuracy"],
            "completion": r["rollout_completion"],
            "entropy": r["spacetime_entropy"],
        }
        for r in ranked[-8:]
    ]
    return summary


def build_atlas(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rules: torch.Tensor,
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
        result = evaluate_rule(model, ca, rule_input, states, steps, return_trajectories=True)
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
