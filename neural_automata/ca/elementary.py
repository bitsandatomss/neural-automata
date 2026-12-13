from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import CellularAutomaton


class ElementaryCA(CellularAutomaton):
    name = "eca"
    grid_dims = 1
    kernel_size = (1, 3)
    rule_dim = 8
    state_channels = 1

    def __init__(self, rule: int | None = None, length: int = 128):
        self.rule = rule
        self.length = length

    def sample_rules(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.rule is not None:
            return torch.full((batch_size,), int(self.rule), dtype=torch.long, device=device)
        return torch.randint(0, 256, (batch_size,), dtype=torch.long, device=device)

    def sample_states(
        self,
        batch_size: int,
        device: torch.device,
        kind: str = "mixed",
    ) -> torch.Tensor:
        length = self.length
        if kind == "random":
            cells = (torch.rand(batch_size, length, device=device) < 0.5).float()
        elif kind == "sparse":
            cells = (torch.rand(batch_size, length, device=device) < 0.04).float()
        elif kind == "single":
            cells = torch.zeros(batch_size, length, device=device)
            pos = torch.randint(0, length, (batch_size,), device=device)
            cells[torch.arange(batch_size, device=device), pos] = 1.0
        elif kind == "block":
            cells = torch.zeros(batch_size, length, device=device)
            start = torch.randint(0, max(1, length - 8), (batch_size,), device=device)
            width = torch.randint(3, 9, (batch_size,), device=device)
            idx = torch.arange(length, device=device).unsqueeze(0)
            mask = (idx >= start.unsqueeze(1)) & (idx < (start + width).unsqueeze(1))
            cells = mask.float()
        elif kind == "periodic":
            cells = torch.zeros(batch_size, length, device=device)
            period = torch.randint(2, 9, (batch_size, 1), device=device)
            idx = torch.arange(length, device=device).unsqueeze(0)
            phase = torch.randint(0, 2, (batch_size, 1), device=device)
            cells = ((idx + phase) % period == 0).float()
        elif kind == "mixed":
            choices = torch.randint(0, 5, (batch_size,), device=device)
            cells = (torch.rand(batch_size, length, device=device) < 0.5).float()
            for k, generator in enumerate(
                [
                    lambda m: (torch.rand(int(m.sum()), length, device=device) < 0.5).float(),
                    lambda m: (torch.rand(int(m.sum()), length, device=device) < 0.04).float(),
                    lambda m: self._single(int(m.sum()), length, device),
                    lambda m: self._block(int(m.sum()), length, device),
                    lambda m: self._periodic(int(m.sum()), length, device),
                ]
            ):
                mask = choices == k
                n = int(mask.sum())
                if n:
                    cells[mask] = generator(mask)
        else:
            raise ValueError(f"unknown state kind: {kind}")
        return cells.unsqueeze(1).unsqueeze(2)

    def _single(self, batch_size: int, length: int, device: torch.device) -> torch.Tensor:
        cells = torch.zeros(batch_size, length, device=device)
        pos = torch.randint(0, length, (batch_size,), device=device)
        cells[torch.arange(batch_size, device=device), pos] = 1.0
        return cells

    def _block(self, batch_size: int, length: int, device: torch.device) -> torch.Tensor:
        start = torch.randint(0, max(1, length - 8), (batch_size,), device=device)
        width = torch.randint(3, 9, (batch_size,), device=device)
        idx = torch.arange(length, device=device).unsqueeze(0)
        mask = (idx >= start.unsqueeze(1)) & (idx < (start + width).unsqueeze(1))
        return mask.float()

    def _periodic(self, batch_size: int, length: int, device: torch.device) -> torch.Tensor:
        period = torch.randint(2, 9, (batch_size, 1), device=device)
        idx = torch.arange(length, device=device).unsqueeze(0)
        phase = torch.randint(0, 2, (batch_size, 1), device=device)
        return ((idx + phase) % period == 0).float()

    def rule_bits(self, rules: torch.Tensor) -> torch.Tensor:
        rules = rules.to(dtype=torch.long)
        shifts = torch.arange(8, device=rules.device)
        return ((rules.unsqueeze(1) >> shifts) & 1).float()

    def step(self, state: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        rules = rules.to(state.device)
        bits = self.rule_bits(rules)
        padded = F.pad(state, (1, 1, 0, 0), mode="circular")
        left = padded[..., :, :-2]
        center = padded[..., :, 1:-1]
        right = padded[..., :, 2:]
        index = (4.0 * left + 2.0 * center + right).long()
        nxt = torch.gather(bits, 1, index.reshape(bits.shape[0], -1))
        return (nxt.reshape_as(state) > 0.5).float()

    def rule_planes(self, rules: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bits = self.rule_bits(rules)
        return bits[:, :, None, None].expand(-1, -1, height, width)

    def rule_label(self, rules: torch.Tensor) -> list[str]:
        return [f"rule {int(r)}" for r in rules.detach().cpu()]

    def bits_from_rule(self, rule: int) -> list[int]:
        return [(int(rule) >> i) & 1 for i in range(8)]

    def config(self) -> dict:
        return {"name": self.name, "rule": self.rule, "length": self.length}

    @classmethod
    def from_config(cls, config: dict) -> "ElementaryCA":
        return cls(rule=config.get("rule"), length=int(config.get("length", 128)))
