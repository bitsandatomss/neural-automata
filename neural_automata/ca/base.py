from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class CellularAutomaton(ABC):
    name: str = "ca"
    grid_dims: int = 1
    kernel_size: tuple[int, int] = (1, 3)
    rule_dim: int = 8
    state_channels: int = 1

    @abstractmethod
    def sample_rules(self, batch_size: int, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def sample_states(
        self,
        batch_size: int,
        device: torch.device,
        kind: str = "mixed",
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def step(self, state: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def rule_planes(
        self,
        rules: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def rollout(
        self,
        state: torch.Tensor,
        rules: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        frames = [state]
        current = state
        for _ in range(steps):
            current = self.step(current, rules)
            frames.append(current)
        return torch.stack(frames, dim=1)

    def rule_label(self, rules: torch.Tensor) -> list[str]:
        return [str(int(r)) for r in rules.detach().cpu()]

    def state_shape(self, batch_size: int, size: int, device: torch.device) -> tuple[int, ...]:
        if self.grid_dims == 1:
            return (batch_size, self.state_channels, 1, size)
        return (batch_size, self.state_channels, size, size)

    def config(self) -> dict:
        return {"name": self.name}

    @classmethod
    def from_config(cls, config: dict) -> "CellularAutomaton":
        raise NotImplementedError
