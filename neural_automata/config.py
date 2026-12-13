from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DemoConfig:
    out_dir: str = "artifacts/demo"
    device: str | None = None
    seed: int = 0
    fast: bool = False
    ca: str = "eca"
    mode: str = "context"
    context: int = 4
    length: int = 128
    rules_limit: int = 256
    train_steps: int = 2500
    batch_size: int = 64
    unroll: int = 4
    hidden: int = 64
    depth: int = 6
    lr: float = 3e-4
    eval_steps: int = 32
    eval_batch: int = 16
    train_frac: float = 0.70
    val_frac: float = 0.10
    ensemble: int = 3
    ensemble_steps: int = 1200
    ensemble_unroll: int = 4
    ensemble_bagging: float = 0.80
    hybrid_batch: int = 32
    hybrid_steps: int = 24
    surrogate_cost: float = 0.01
    exact_cost: float = 1.0
    discovery_steps: int = 32
    discovery_ic: int = 12
    discovery_top_k: int = 8
    fitness: str = "entropy"
    plots: bool = True
    save_checkpoints: bool = True

    def resolved(self) -> "DemoConfig":
        data = asdict(self)
        if self.fast:
            defaults = asdict(DemoConfig())
            fast_values = {
                "length": 96,
                "rules_limit": 128,
                "train_steps": 900,
                "batch_size": 32,
                "unroll": 3,
                "hidden": 48,
                "depth": 4,
                "eval_steps": 24,
                "eval_batch": 8,
                "ensemble": 2,
                "ensemble_steps": 500,
                "ensemble_unroll": 3,
                "hybrid_batch": 16,
                "hybrid_steps": 16,
                "discovery_steps": 24,
                "discovery_ic": 8,
                "discovery_top_k": 6,
            }
            for key, value in fast_values.items():
                if data[key] == defaults[key]:
                    data[key] = value
        if data["mode"] not in {"rule", "context"}:
            raise ValueError(f"unknown mode: {data['mode']}")
        if int(data["context"]) < 1:
            raise ValueError("context must be at least 1")
        if not 0.0 < data["train_frac"] < 1.0:
            raise ValueError("train_frac must be in (0, 1)")
        if not 0.0 <= data["val_frac"] < 1.0 or data["train_frac"] + data["val_frac"] >= 1.0:
            raise ValueError("train_frac + val_frac must be below 1")
        return DemoConfig(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DemoConfig":
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})

    @property
    def path(self) -> Path:
        return Path(self.out_dir)
