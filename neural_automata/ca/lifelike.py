from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import CellularAutomaton


class LifeLikeCA(CellularAutomaton):
    name = "life"
    grid_dims = 2
    kernel_size = (3, 3)
    rule_dim = 18
    state_channels = 1

    def __init__(self, birth: list[int] | None = None, survive: list[int] | None = None, size: int = 64):
        self.birth = birth
        self.survive = survive
        self.size = size

    @staticmethod
    def encode_rule(birth: list[int], survive: list[int]) -> torch.Tensor:
        bits = torch.zeros(18)
        for c in birth:
            if 0 <= c <= 8:
                bits[c] = 1.0
        for c in survive:
            if 0 <= c <= 8:
                bits[9 + c] = 1.0
        return bits

    @staticmethod
    def decode_rule(bits: torch.Tensor) -> tuple[list[int], list[int]]:
        bits = bits.detach().cpu().reshape(-1)
        birth = [i for i in range(9) if float(bits[i]) > 0.5]
        survive = [i for i in range(9) if float(bits[9 + i]) > 0.5]
        return birth, survive

    @staticmethod
    def format_rule(bits: torch.Tensor) -> str:
        birth, survive = LifeLikeCA.decode_rule(bits)
        b = "".join(str(c) for c in birth) or "-"
        s = "".join(str(c) for c in survive) or "-"
        return f"B{b}/S{s}"

    def sample_rules(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.birth is not None and self.survive is not None:
            bits = self.encode_rule(self.birth, self.survive).to(device)
            return bits.unsqueeze(0).expand(batch_size, -1).contiguous()
        birth = (torch.rand(batch_size, 9, device=device) < 0.30).float()
        survive = (torch.rand(batch_size, 9, device=device) < 0.45).float()
        return torch.cat([birth, survive], dim=1)

    def sample_states(
        self,
        batch_size: int,
        device: torch.device,
        kind: str = "mixed",
    ) -> torch.Tensor:
        size = self.size
        if kind == "random":
            cells = (torch.rand(batch_size, size, size, device=device) < 0.2).float()
        elif kind == "sparse":
            cells = (torch.rand(batch_size, size, size, device=device) < 0.04).float()
        elif kind == "single":
            cells = torch.zeros(batch_size, size, size, device=device)
            rows = torch.randint(0, size, (batch_size,), device=device)
            cols = torch.randint(0, size, (batch_size,), device=device)
            cells[torch.arange(batch_size, device=device), rows, cols] = 1.0
        elif kind == "block":
            cells = torch.zeros(batch_size, size, size, device=device)
            rows = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
            cols = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
            for dr in range(3):
                for dc in range(3):
                    cells[torch.arange(batch_size, device=device), rows + dr, cols + dc] = 1.0
        elif kind == "glider":
            cells = torch.zeros(batch_size, size, size, device=device)
            rows = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
            cols = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
            pattern = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
            for dr, dc in pattern:
                cells[torch.arange(batch_size, device=device), rows + dr, cols + dc] = 1.0
        elif kind == "mixed":
            choices = torch.randint(0, 4, (batch_size,), device=device)
            cells = (torch.rand(batch_size, size, size, device=device) < 0.2).float()
            generators = [
                lambda n: (torch.rand(n, size, size, device=device) < 0.2).float(),
                lambda n: (torch.rand(n, size, size, device=device) < 0.04).float(),
                lambda n: self._block_batch(n, size, device),
                lambda n: self._glider_batch(n, size, device),
            ]
            for k, generator in enumerate(generators):
                mask = choices == k
                n = int(mask.sum())
                if n:
                    cells[mask] = generator(n)
        else:
            raise ValueError(f"unknown state kind: {kind}")
        return cells.unsqueeze(1)

    def _block_batch(self, batch_size: int, size: int, device: torch.device) -> torch.Tensor:
        cells = torch.zeros(batch_size, size, size, device=device)
        rows = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
        cols = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
        for dr in range(3):
            for dc in range(3):
                cells[torch.arange(batch_size, device=device), rows + dr, cols + dc] = 1.0
        return cells

    def _glider_batch(self, batch_size: int, size: int, device: torch.device) -> torch.Tensor:
        cells = torch.zeros(batch_size, size, size, device=device)
        rows = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
        cols = torch.randint(0, max(1, size - 5), (batch_size,), device=device)
        for dr, dc in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
            cells[torch.arange(batch_size, device=device), rows + dr, cols + dc] = 1.0
        return cells

    def step(self, state: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        rules = rules.to(state.device, dtype=torch.float32)
        birth = (rules[:, :9] > 0.5).long()
        survive = (rules[:, 9:] > 0.5).long()
        height, width = state.shape[-2:]
        padded = F.pad(state, (1, 1, 1, 1), mode="circular")
        count = torch.zeros_like(state)
        for i in range(3):
            for j in range(3):
                if i == 1 and j == 1:
                    continue
                count = count + padded[:, :, i : i + height, j : j + width]
        count = count.round().long()
        flat = count.reshape(count.shape[0], -1)
        b = torch.gather(birth, 1, flat).reshape_as(state).bool()
        s = torch.gather(survive, 1, flat).reshape_as(state).bool()
        alive = state > 0.5
        return torch.where(alive, s, b).float()

    def rule_planes(self, rules: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bits = rules.to(dtype=torch.float32)
        return bits[:, :, None, None].expand(-1, -1, height, width)

    def rule_label(self, rules: torch.Tensor) -> list[str]:
        return [self.format_rule(r) for r in rules]

    def config(self) -> dict:
        return {
            "name": self.name,
            "birth": self.birth,
            "survive": self.survive,
            "size": self.size,
        }

    @classmethod
    def from_config(cls, config: dict) -> "LifeLikeCA":
        return cls(
            birth=config.get("birth"),
            survive=config.get("survive"),
            size=int(config.get("size", 64)),
        )
