from __future__ import annotations

import zlib

import numpy as np
import torch
from scipy import ndimage


def _frames(traj: torch.Tensor) -> torch.Tensor:
    if traj.dim() == 5:
        return traj[:, :, 0]
    if traj.dim() == 4:
        return traj
    raise ValueError(f"expected (B,T,1,H,W) or (B,T,H,W), got {tuple(traj.shape)}")


def density(traj: torch.Tensor) -> torch.Tensor:
    frames = _frames(traj)
    return frames.mean(dim=(-1, -2))


def activity(traj: torch.Tensor) -> torch.Tensor:
    frames = _frames(traj)
    if frames.shape[1] < 2:
        return torch.zeros(frames.shape[:2], device=frames.device)
    diff = (frames[:, 1:] - frames[:, :-1]).abs().mean(dim=(-1, -2))
    first = torch.zeros_like(diff[:, :1])
    return torch.cat([first, diff], dim=1)


def shannon_entropy(traj: torch.Tensor, n_states: int = 2) -> torch.Tensor:
    frames = _frames(traj)
    flat = frames.reshape(frames.shape[0], -1)
    if n_states == 2:
        p = flat.mean(dim=1).clamp(0.0, 1.0)
        entropy = torch.zeros_like(p)
        interior = (p > 0) & (p < 1)
        if interior.any():
            q = p[interior]
            entropy[interior] = -(q * q.log2() + (1 - q) * (1 - q).log2())
        return entropy
    result = []
    for row in flat:
        counts = torch.bincount(row.long().clamp(0, n_states - 1), minlength=n_states).float()
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        result.append(-(probs * probs.log2()).sum())
    return torch.stack(result)


def spacetime_lz_ratio(traj: torch.Tensor) -> torch.Tensor:
    frames = _frames(traj)
    arrays = frames.detach().cpu().numpy().astype(np.uint8)
    ratios = []
    for sample in arrays:
        flat = sample.reshape(-1)
        packed = np.packbits(flat)
        compressed = zlib.compress(packed.tobytes(), level=9)
        ratios.append(len(compressed) / max(1, flat.size))
    return torch.tensor(ratios, dtype=torch.float32)


def structure_metrics(traj: torch.Tensor, connectivity: int = 2) -> dict[str, np.ndarray]:
    frames = _frames(traj)
    final = frames[:, -1].detach().cpu().numpy().astype(np.uint8)
    structure = np.ones((3, 3), dtype=np.uint8) if connectivity == 2 else None
    components, largest, live, area = [], [], [], []
    for sample in final:
        labeled, n = ndimage.label(sample, structure=structure)
        components.append(n)
        if n:
            sizes = np.bincount(labeled.reshape(-1))[1:]
            largest.append(int(sizes.max()))
        else:
            largest.append(0)
        live.append(int(sample.sum()))
        rows = np.any(sample, axis=1)
        cols = np.any(sample, axis=0)
        if rows.any() and cols.any():
            r = np.where(rows)[0]
            c = np.where(cols)[0]
            area.append(int((r[-1] - r[0] + 1) * (c[-1] - c[0] + 1)))
        else:
            area.append(0)
    return {
        "components": np.asarray(components),
        "largest": np.asarray(largest),
        "live": np.asarray(live),
        "bbox_area": np.asarray(area),
    }


def macro_summary(traj: torch.Tensor) -> dict[str, float]:
    frames = _frames(traj)
    density_t = density(traj)
    activity_t = activity(traj)
    entropy = shannon_entropy(traj).mean().item()
    lz = spacetime_lz_ratio(traj).mean().item()
    return {
        "final_density": float(density_t[:, -1].mean().item()),
        "mean_density": float(density_t.mean().item()),
        "mean_activity": float(activity_t.mean().item()),
        "spacetime_entropy": float(entropy),
        "spacetime_lz_ratio": float(lz),
        "size": int(frames.shape[-2] * frames.shape[-1]),
        "frames": int(frames.shape[1]),
    }
