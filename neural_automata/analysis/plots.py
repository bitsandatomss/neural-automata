from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from ..ca.base import CellularAutomaton
from ..ca.elementary import ElementaryCA
from ..utils.seeding import rng
from .metrics import surrogate_rollout

COLORS = {
    "train": "#2563eb",
    "val": "#d97706",
    "test": "#dc2626",
    "eval": "#7c3aed",
    "exact": "#111827",
    "surrogate": "#dc2626",
    "hybrid": "#059669",
    "random": "#6b7280",
    "periodic": "#7c3aed",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d1d5db",
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _rho(x: list[float], y: list[float]) -> float | None:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.ptp(a[mask]) < 1e-12 or np.ptp(b[mask]) < 1e-12:
        return None
    return float(spearmanr(a[mask], b[mask]).statistic)


def plot_atlas(atlas: dict[str, Any], out_dir: str | Path) -> list[Path]:
    _style()
    rows = atlas["rows"]
    out_dir = Path(out_dir)
    predictors = [
        ("normalized_average_sensitivity", "Normalized average sensitivity"),
        ("spacetime_lz_ratio", "Spacetime LZ ratio"),
        ("fourier_high_degree_fraction", "High-degree Fourier weight"),
        ("damage_growth_rate", "Damage growth rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, (key, label) in zip(axes.flat, predictors):
        for split in sorted({row["split"] for row in rows}):
            group = [row for row in rows if row["split"] == split]
            ax.scatter(
                [row[key] for row in group],
                [row["final_cell_accuracy"] for row in group],
                s=18,
                alpha=0.65,
                label=split,
                color=COLORS.get(split, "#7c3aed"),
                edgecolors="none",
            )
        rho = _rho([row[key] for row in rows], [row["final_cell_accuracy"] for row in rows])
        title = f"{label} vs final cell accuracy"
        if rho is not None:
            title += f"  (rho={rho:.2f})"
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_ylabel("Final cell accuracy")
        ax.set_ylim(-0.02, 1.02)
    axes.flat[0].legend(frameon=False)
    path = _save(fig, out_dir / "atlas_scatter.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    classes = sorted({row["wolfram_class"] for row in rows if row.get("wolfram_class") is not None})
    data = [
        [row["final_cell_accuracy"] for row in rows if row.get("wolfram_class") == cls]
        for cls in classes
    ]
    if data:
        ax.boxplot(data, tick_labels=[f"class {c}" for c in classes], showfliers=False)
        ax.set_ylabel("Final cell accuracy")
        ax.set_title("Learnability by empirical Wolfram class")
    else:
        ax.text(0.5, 0.5, "No ECA class labels", ha="center", va="center")
        ax.set_axis_off()
    path2 = _save(fig, out_dir / "atlas_class.png")
    return [path, path2]


def plot_horizons(atlas: dict[str, Any], out_dir: str | Path, limit: int = 6) -> Path:
    _style()
    rows = atlas["rows"]
    ranked = sorted(rows, key=lambda r: r["final_cell_accuracy"])
    chosen = ranked[: limit // 2] + ranked[-(limit - limit // 2) :]
    fig, ax = plt.subplots(figsize=(7, 4))
    for row in chosen:
        curve = row["cell_accuracy_curve"]
        ax.plot(range(len(curve)), curve, marker="o", markersize=2, label=row["rule_label"])
    ax.set_xlabel("Step")
    ax.set_ylabel("Cell accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Predictability horizons: best and worst rules")
    ax.legend(frameon=False, ncol=2)
    return _save(fig, out_dir / "horizons.png")


def plot_spacetime(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rules: list[torch.Tensor],
    labels: list[str],
    steps: int,
    device: torch.device | str,
    out_dir: str | Path,
    seed: int = 0,
) -> Path:
    _style()
    device = torch.device(device)
    out_dir = Path(out_dir)
    if isinstance(ca, ElementaryCA):
        with rng(seed):
            state = ca.sample_states(1, device, kind="random")
        fig, axes = plt.subplots(2, len(rules), figsize=(3.2 * len(rules), 5.2), squeeze=False)
        for index, (rule, label) in enumerate(zip(rules, labels)):
            rule_input = rule.reshape(1)
            batch_rules = rule_input.expand(1).to(device)
            with torch.no_grad():
                exact = ca.rollout(state, batch_rules, steps)
            predicted = surrogate_rollout(model, ca, state, batch_rules, steps)
            exact_np = exact[0, :, 0, 0].detach().cpu().numpy()
            pred_np = predicted[0, :, 0, 0].detach().cpu().numpy()
            axes[0, index].imshow(exact_np, aspect="auto", cmap="binary", interpolation="nearest")
            axes[0, index].set_title(f"{label} exact")
            axes[1, index].imshow(pred_np, aspect="auto", cmap="binary", interpolation="nearest")
            accuracy = float((exact == predicted).float().mean().item())
            axes[1, index].set_title(f"surrogate (acc {accuracy:.2f})")
            for ax in axes[:, index]:
                ax.set_xlabel("space")
                ax.set_ylabel("time")
        return _save(fig, out_dir / "spacetime.png")
    with rng(seed):
        state = ca.sample_states(1, device, kind="glider")
    fig, axes = plt.subplots(2, len(rules), figsize=(3.2 * len(rules), 3.4), squeeze=False)
    for index, (rule, label) in enumerate(zip(rules, labels)):
        rule_input = rule.reshape(1, -1)
        batch_rules = rule_input.expand(1, -1).to(device)
        with torch.no_grad():
            exact = ca.rollout(state, batch_rules, steps)
        predicted = surrogate_rollout(model, ca, state, batch_rules, steps)
        axes[0, index].imshow(exact[0, -1, 0].detach().cpu().numpy(), cmap="binary", interpolation="nearest")
        axes[0, index].set_title(f"{label} exact")
        axes[1, index].imshow(predicted[0, -1, 0].detach().cpu().numpy(), cmap="binary", interpolation="nearest")
        axes[1, index].set_title("surrogate")
        for ax in axes[:, index]:
            ax.set_xticks([])
            ax.set_yticks([])
    return _save(fig, out_dir / "spacetime.png")


def plot_damage(atlas: dict[str, Any], out_dir: str | Path, limit: int = 6) -> Path:
    _style()
    rows = sorted(atlas["rows"], key=lambda r: r["damage_growth_rate"])
    chosen = rows[: limit // 2] + rows[-(limit - limit // 2) :]
    fig, ax = plt.subplots(figsize=(7, 4))
    for row in chosen:
        ax.plot(row["damage_curve"], marker="o", markersize=2, label=row["rule_label"])
    ax.set_xlabel("Step")
    ax.set_ylabel("Normalized Hamming damage")
    ax.set_title("Damage spreading: low and high sensitivity rules")
    ax.legend(frameon=False, ncol=2)
    return _save(fig, out_dir / "damage.png")


def plot_hybrid(hybrid: dict[str, Any], out_dir: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label, color in [
        ("threshold_curve", "uncertainty threshold", COLORS["hybrid"]),
        ("random_curve", "random oracle", COLORS["random"]),
        ("periodic_curve", "periodic oracle", COLORS["periodic"]),
    ]:
        curve = hybrid[key]
        axes[0].plot(
            [point["cost"] for point in curve],
            [point["rollout_completion"] for point in curve],
            marker="o",
            markersize=3,
            label=label,
            color=color,
        )
        axes[1].plot(
            [point["cost"] for point in curve],
            [point["mean_cell_accuracy"] for point in curve],
            marker="o",
            markersize=3,
            label=label,
            color=color,
        )
    axes[0].scatter(
        [hybrid["exact"]["cost"]],
        [hybrid["exact"]["rollout_completion"]],
        marker="*",
        s=120,
        color=COLORS["exact"],
        label="exact",
        zorder=5,
    )
    axes[0].scatter(
        [hybrid["surrogate"]["cost"]],
        [hybrid["surrogate"]["rollout_completion"]],
        marker="X",
        s=90,
        color=COLORS["surrogate"],
        label="surrogate",
        zorder=5,
    )
    axes[1].scatter(
        [hybrid["exact"]["cost"]],
        [hybrid["exact"]["mean_cell_accuracy"]],
        marker="*",
        s=120,
        color=COLORS["exact"],
        zorder=5,
    )
    axes[1].scatter(
        [hybrid["surrogate"]["cost"]],
        [hybrid["surrogate"]["mean_cell_accuracy"]],
        marker="X",
        s=90,
        color=COLORS["surrogate"],
        zorder=5,
    )
    axes[0].set_xlabel("Abstract cost")
    axes[0].set_ylabel("Rollout completion")
    axes[0].set_title("Cost vs exact rollout completion")
    axes[1].set_xlabel("Abstract cost")
    axes[1].set_ylabel("Mean cell accuracy")
    axes[1].set_title("Cost vs cell accuracy")
    axes[0].legend(frameon=False)
    return _save(fig, out_dir / "hybrid_curve.png")


def plot_discovery(discovery: dict[str, Any], out_dir: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    surrogate = np.asarray(discovery["surrogate_scores"])
    true = np.asarray(discovery["true_scores"])
    axes[0].scatter(surrogate, true, s=24, color="#2563eb", alpha=0.7, edgecolors="none")
    selected = np.asarray([row["index"] for row in discovery["selected"]])
    axes[0].scatter(
        surrogate[selected],
        true[selected],
        s=60,
        facecolors="none",
        edgecolors=COLORS["surrogate"],
        linewidths=1.5,
        label="validated top-k",
    )
    axes[0].set_xlabel("Surrogate score")
    axes[0].set_ylabel("Exact score")
    rho = discovery.get("spearman_surrogate_true")
    title = "Surrogate ranking of unseen rules"
    if rho is not None:
        title += f"  (rho={rho:.2f})"
    axes[0].set_title(title)
    axes[0].legend(frameon=False)
    axes[1].bar(
        ["surrogate\ntop-k", "random\nbaseline"],
        [discovery["precision_at_k"], discovery["random_precision_mean"]],
        yerr=[0.0, discovery["random_precision_std"]],
        color=[COLORS["hybrid"], COLORS["random"]],
        capsize=4,
    )
    axes[1].set_ylabel("Top-k precision")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"Precision@{discovery['top_k']} on held-out rules")
    return _save(fig, out_dir / "discovery.png")


def plot_training(history: dict[str, Any], out_dir: str | Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    if history.get("loss"):
        steps, losses = zip(*history["loss"])
        axes[0].plot(steps, losses, color="#2563eb")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("BCE loss")
        axes[0].set_title("Training loss")
    if history.get("val"):
        steps = [entry["step"] for entry in history["val"]]
        axes[1].plot(steps, [entry["teacher_forced_accuracy"] for entry in history["val"]], label="teacher forced")
        axes[1].plot(steps, [entry["mean_cell_accuracy"] for entry in history["val"]], label="free running")
        axes[1].plot(steps, [entry["completion"] for entry in history["val"]], label="completion")
        axes[1].set_ylim(-0.02, 1.02)
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Score")
        axes[1].set_title("Validation")
        axes[1].legend(frameon=False)
    return _save(fig, out_dir / "training.png")


def plot_context_spacetime(
    model: torch.nn.Module,
    ca: CellularAutomaton,
    rules: list[torch.Tensor],
    labels: list[str],
    context: int,
    steps: int,
    device: torch.device | str,
    out_dir: str | Path,
    seed: int = 0,
) -> Path:
    _style()
    from ..context import context_rollout

    device = torch.device(device)
    out_dir = Path(out_dir)
    if isinstance(ca, ElementaryCA):
        with rng(seed):
            state = ca.sample_states(1, device, kind="random")
        fig, axes = plt.subplots(2, len(rules), figsize=(3.2 * len(rules), 5.2), squeeze=False)
        for index, (rule, label) in enumerate(zip(rules, labels)):
            rule_input = rule.reshape(1)
            batch_rules = rule_input.expand(1).to(device)
            with torch.no_grad():
                exact = ca.rollout(state, batch_rules, context + steps - 1)
            predicted = context_rollout(model, exact[:, :context], steps)
            exact_np = exact[0, context:, 0, 0].detach().cpu().numpy()
            pred_np = predicted[0, :, 0, 0].detach().cpu().numpy()
            axes[0, index].imshow(exact_np, aspect="auto", cmap="binary", interpolation="nearest")
            axes[0, index].set_title(f"{label} exact")
            axes[1, index].imshow(pred_np, aspect="auto", cmap="binary", interpolation="nearest")
            accuracy = float((exact[:, context:] == predicted).float().mean().item())
            axes[1, index].set_title(f"context surrogate (acc {accuracy:.2f})")
            for ax in axes[:, index]:
                ax.set_xlabel("space")
                ax.set_ylabel("time after context")
        return _save(fig, out_dir / "spacetime.png")
    with rng(seed):
        state = ca.sample_states(1, device, kind="glider")
    fig, axes = plt.subplots(2, len(rules), figsize=(3.2 * len(rules), 3.4), squeeze=False)
    for index, (rule, label) in enumerate(zip(rules, labels)):
        rule_input = rule.reshape(1, -1)
        batch_rules = rule_input.expand(1, -1).to(device)
        with torch.no_grad():
            exact = ca.rollout(state, batch_rules, context + steps - 1)
        predicted = context_rollout(model, exact[:, :context], steps)
        axes[0, index].imshow(exact[0, -1, 0].detach().cpu().numpy(), cmap="binary", interpolation="nearest")
        axes[0, index].set_title(f"{label} exact")
        axes[1, index].imshow(predicted[0, -1, 0].detach().cpu().numpy(), cmap="binary", interpolation="nearest")
        axes[1, index].set_title("context surrogate")
        for ax in axes[:, index]:
            ax.set_xticks([])
            ax.set_yticks([])
    return _save(fig, out_dir / "spacetime.png")


def image_to_base64(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("ascii")
