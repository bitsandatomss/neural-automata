from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..analysis.metrics import rollout_metrics, surrogate_rollout, teacher_forced_accuracy
from ..ca.base import CellularAutomaton
from ..ca.elementary import ElementaryCA
from ..ca.lifelike import LifeLikeCA
from ..utils.seeding import rng, seed_everything
from .conv_surrogate import ConvSurrogate


class RulePool:
    def __init__(self, ca: CellularAutomaton, rules: torch.Tensor | None = None):
        self.ca = ca
        self.rules = rules

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.rules is None:
            return self.ca.sample_rules(batch_size, device)
        indices = torch.randint(0, len(self.rules), (batch_size,), device=self.rules.device)
        return self.rules[indices].to(device)


def make_validation_batch(
    ca: CellularAutomaton,
    batch_size: int,
    steps: int,
    device: torch.device,
    rules: torch.Tensor | None = None,
    seed: int = 0,
):
    with rng(seed):
        states = ca.sample_states(batch_size, device, kind="mixed")
        if rules is None:
            rule_batch = ca.sample_rules(batch_size, device)
        else:
            indices = torch.randint(0, len(rules), (batch_size,), device=rules.device)
            rule_batch = rules[indices].to(device)
        trajectory = ca.rollout(states, rule_batch, steps)
    return states, rule_batch, trajectory


def train_surrogate(
    ca: CellularAutomaton,
    model: ConvSurrogate,
    steps: int,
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
    val_states, val_rule_batch, val_trajectory = make_validation_batch(
        ca, val_batch, val_steps, device, rules=val_rules, seed=seed + 999
    )

    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: dict[str, Any] = {"loss": [], "val": []}

    for step in range(1, steps + 1):
        model.train()
        rules = pool.sample(batch_size, device)
        initial = ca.sample_states(batch_size, device, kind="mixed")
        trajectory = ca.rollout(initial, rules, unroll)
        height, width = initial.shape[-2:]
        planes = ca.rule_planes(rules, height, width)
        current = trajectory[:, 0]
        loss = torch.zeros((), device=device)
        for t in range(unroll):
            logits = model(current, planes)
            target = trajectory[:, t + 1]
            loss = loss + F.binary_cross_entropy_with_logits(logits, target)
            prob = torch.sigmoid(logits)
            if hard:
                current = (prob > 0.5).float() + prob - prob.detach()
            else:
                current = prob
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
            predicted = surrogate_rollout(model, ca, val_states, val_rule_batch, val_steps)
            metrics = rollout_metrics(val_trajectory, predicted)
            tf = teacher_forced_accuracy(model, ca, val_trajectory, val_rule_batch)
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


def train_ensemble(
    ca: CellularAutomaton,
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
        history = train_surrogate(
            ca,
            model,
            steps=steps,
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


def save_checkpoint(
    path: str | Path,
    model: ConvSurrogate,
    ca: CellularAutomaton,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_config": model.config,
        "ca_config": ca.config(),
        "extra": extra or {},
    }
    torch.save(payload, path)


def ca_from_config(config: dict[str, Any]) -> CellularAutomaton:
    name = config.get("name")
    if name == "eca":
        return ElementaryCA.from_config(config)
    if name == "life":
        return LifeLikeCA.from_config(config)
    raise ValueError(f"unknown automaton: {name}")


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[ConvSurrogate, CellularAutomaton, dict[str, Any]]:
    device = torch.device(device)
    payload = torch.load(path, map_location=device, weights_only=False)
    model_config = dict(payload["model_config"])
    if "kernel" in model_config:
        model_config["kernel"] = tuple(model_config["kernel"])
    model = ConvSurrogate(**model_config)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    ca = ca_from_config(payload["ca_config"])
    return model, ca, payload
