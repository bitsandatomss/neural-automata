from __future__ import annotations

import torch


def predict_stats(
    models: list[torch.nn.Module],
    state: torch.Tensor,
    rule_planes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = []
    for model in models:
        model.eval()
        with torch.no_grad():
            probs.append(torch.sigmoid(model(state, rule_planes)))
    stacked = torch.stack(probs, dim=0)
    return stacked.mean(dim=0), stacked.std(dim=0, correction=0)
