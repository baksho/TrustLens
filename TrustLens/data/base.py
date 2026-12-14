"""Common containers for datasets and evaluation splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch


@dataclass
class Split:
    """One evaluation or training split.

    inputs:   model inputs, e.g. {"x": images} or {"tokens": ..., "lengths": ...}
    y:        integer labels (the labels the model is scored against)
    meta:     per-sample metadata used by audits (groups, spurious attribute,
              trigger positions, identity flags, ...)
    family:   which shift family this split belongs to ("id", "rho_sweep",
              "cifar10c/gaussian_noise", "civil_phi", "civil_subgroup")
    severity: 0 for in-distribution, larger = stronger shift (None if not ordered)
    """

    name: str
    inputs: dict[str, torch.Tensor]
    y: torch.Tensor
    meta: dict[str, np.ndarray] = field(default_factory=dict)
    family: str = "id"
    severity: float | None = 0.0
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def subset(self, idx, name: str | None = None) -> "Split":
        idx_t = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        idx_n = np.asarray(idx)
        return Split(
            name=name or self.name,
            inputs={k: v[idx_t] for k, v in self.inputs.items()},
            y=self.y[idx_t],
            meta={k: v[idx_n] for k, v in self.meta.items()},
            family=self.family,
            severity=self.severity,
            info=dict(self.info, subset_of=self.name),
        )


@dataclass
class LazySplit:
    """A split that is only materialised when needed (e.g. one CIFAR-10-C file)."""

    name: str
    family: str
    severity: float | None
    loader: Callable[[], Split]

    def load(self) -> Split:
        split = self.loader()
        split.name, split.family, split.severity = self.name, self.family, self.severity
        return split


@dataclass
class TrackData:
    train: Split
    val: Split
    test: Split                     # in-distribution test
    shifts: list[LazySplit]         # every shifted evaluation split, ordered
    info: dict = field(default_factory=dict)

    def shift_names(self) -> list[str]:
        return [s.name for s in self.shifts]

    def get_shift(self, name: str) -> Split:
        for s in self.shifts:
            if s.name == name:
                return s.load()
        raise KeyError(f"Unknown shift split '{name}'. Available: {self.shift_names()}")

    def eval_splits(self):
        """Yield (name, LazySplit-like) for the ID test plus all shifts."""
        yield LazySplit(self.test.name, "id", 0.0, lambda: self.test)
        yield from self.shifts


def eager(split: Split) -> LazySplit:
    return LazySplit(split.name, split.family, split.severity, lambda s=split: s)


def rho_to_alignment(rho: float, n_classes: int = 2) -> float:
    """P(spurious attribute agrees with label) for a label-attribute correlation rho.

    Binary (+/-1 coding): corr = 2p - 1  =>  p = (1 + rho) / 2.
    K classes: aligned with prob rho, otherwise uniform over all K classes,
    so P(agree) = rho + (1 - rho) / K; rho = 0 means independence.
    """
    if n_classes == 2:
        return (1.0 + rho) / 2.0
    return rho + (1.0 - rho) / n_classes
