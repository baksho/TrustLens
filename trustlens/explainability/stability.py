"""Explanation stability and per-sample explanation-derived signals."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr


def cosine_rows(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    a = torch.where(valid, a, torch.zeros_like(a))
    b = torch.where(valid, b, torch.zeros_like(b))
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


def spearman_rows(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        v = valid[i]
        if v.sum() >= 3 and np.std(a[i, v]) > 0 and np.std(b[i, v]) > 0:
            out[i] = spearmanr(a[i, v], b[i, v]).statistic
    return out


def attribution_entropy(units: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Entropy of |a| / sum |a| over valid units, normalised to [0, 1]."""
    a = torch.where(valid, units.abs(), torch.zeros_like(units))
    p = a / (a.sum(1, keepdim=True) + 1e-12)
    h = -(p * torch.log(p + 1e-12)).sum(1)
    return h / torch.log(valid.sum(1).float().clamp(min=2))


def top_mass(units: torch.Tensor, valid: torch.Tensor, frac: float = 0.1) -> torch.Tensor:
    a = torch.where(valid, units.abs(), torch.zeros_like(units))
    k = (valid.sum(1).float() * frac).ceil().clamp(min=1).long()
    srt = torch.sort(a, dim=1, descending=True).values
    cums = srt.cumsum(1)
    return cums[torch.arange(len(a)), k - 1] / (a.sum(1) + 1e-12)
