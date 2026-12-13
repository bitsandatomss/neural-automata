from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def circular_pad(x: torch.Tensor, kernel: tuple[int, int]) -> torch.Tensor:
    pad_h = kernel[0] // 2
    pad_w = kernel[1] // 2
    if pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="circular")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel: tuple[int, int], dropout: float = 0.0):
        super().__init__()
        self.kernel = kernel
        self.conv1 = nn.Conv2d(channels, channels, kernel)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel)
        self.norm2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.conv1(circular_pad(x, self.kernel))
        h = self.norm1(h)
        if gamma is not None and beta is not None:
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.conv2(circular_pad(h, self.kernel))
        h = self.norm2(h)
        return F.gelu(x + h)


class ConvSurrogate(nn.Module):
    def __init__(
        self,
        rule_dim: int = 0,
        hidden: int = 64,
        depth: int = 6,
        kernel: tuple[int, int] | list[int] = (1, 3),
        dropout: float = 0.0,
        film: bool = False,
        in_channels: int = 1,
    ):
        super().__init__()
        kernel = tuple(kernel)
        self.config = {
            "rule_dim": rule_dim,
            "hidden": hidden,
            "depth": depth,
            "kernel": kernel,
            "dropout": dropout,
            "film": film,
            "in_channels": in_channels,
        }
        self.kernel = kernel
        self.film = film
        self.input = nn.Conv2d(in_channels + rule_dim, hidden, kernel)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden, kernel, dropout) for _ in range(max(0, depth - 1))]
        )
        self.output = nn.Conv2d(hidden, 1, 1)
        if film:
            self.rule_embed = nn.Sequential(
                nn.Linear(rule_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, 2 * hidden),
            )
        else:
            self.rule_embed = None

    def forward(self, state: torch.Tensor, rule_planes: torch.Tensor | None = None) -> torch.Tensor:
        if rule_planes is not None and self.config["rule_dim"] > 0 and rule_planes.shape[1] > 0:
            h = torch.cat([state, rule_planes], dim=1)
        else:
            h = state
        h = self.input(circular_pad(h, self.kernel))
        gamma = beta = None
        if self.rule_embed is not None and rule_planes is not None:
            rule_bits = rule_planes[:, :, 0, 0]
            gamma, beta = self.rule_embed(rule_bits).chunk(2, dim=1)
        for block in self.blocks:
            h = block(h, gamma, beta)
        return self.output(h)
