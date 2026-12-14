"""Synthetic tabular task with a known spurious shortcut.

Binary label y. Features = [causal | spurious | noise]:
  * causal (d_c dims): class-dependent mean +/- mu_c, unit noise. Predictive in
    every split but noisy (Bayes accuracy from causal alone ~0.84 by default).
  * spurious (d_s dims): encodes an attribute a in {-1,+1} cleanly (small noise).
    a agrees with y with probability p = (1 + rho) / 2. Train/val/ID-test use
    rho_train (0.95); shift splits sweep rho down to 0 (independent).
  * noise (d_n dims): pure N(0,1) distractors.

Shift splits are *coupled*: they share the same y, causal and noise draws and
the same uniform u that decides alignment (aligned = u < p(rho)). Only the
spurious attribute changes with rho, so severity curves are not confounded by
resampling noise.
"""

from __future__ import annotations

import numpy as np
import torch

from trustlens.data.base import LazySplit, Split, TrackData, eager, rho_to_alignment
from trustlens.utils.seeding import derive_seed


def _draw_base(n: int, rng: np.random.Generator, cfg) -> dict:
    y = rng.integers(0, 2, size=n)
    sign = 2.0 * y - 1.0
    causal = sign[:, None] * cfg["mu_causal"] + rng.normal(0, 1.0, size=(n, cfg["d_causal"]))
    spur_noise = rng.normal(0, cfg["sigma_spurious"], size=(n, cfg["d_spurious"]))
    noise = rng.normal(0, 1.0, size=(n, cfg["d_noise"]))
    u = rng.random(n)
    return {"y": y, "sign": sign, "causal": causal, "spur_noise": spur_noise, "noise": noise, "u": u}


def _realise(base: dict, rho: float, cfg, name: str, family: str, severity) -> Split:
    p = rho_to_alignment(rho, 2)
    aligned = base["u"] < p
    attr = np.where(aligned, base["sign"], -base["sign"])
    spurious = attr[:, None] * cfg["mu_spurious"] + base["spur_noise"]
    x = np.concatenate([base["causal"], spurious, base["noise"]], axis=1).astype(np.float32)
    meta = {
        "spurious_aligned": aligned.astype(bool),
        "group": (base["y"] * 2 + aligned.astype(int)).astype(np.int64),  # (y, aligned)
        "rho": np.full(len(x), rho, dtype=np.float32),
    }
    return Split(name, {"x": torch.from_numpy(x)}, torch.from_numpy(base["y"].astype(np.int64)),
                 meta, family=family, severity=severity, info={"rho": rho})


def spurious_feature_indices(cfg) -> list[int]:
    start = cfg["d_causal"]
    return list(range(start, start + cfg["d_spurious"]))


def make_tabular_data(seed: int, cfg) -> TrackData:
    """cfg = track_cfg['data'] (see configs/track_synthetic_tabular.yaml)."""
    rng = np.random.default_rng(derive_seed(seed, "synthetic_tabular_data"))
    rho_train = cfg["rho_train"]
    train = _realise(_draw_base(cfg["n_train"], rng, cfg), rho_train, cfg, "train", "id", 0.0)
    val = _realise(_draw_base(cfg["n_val"], rng, cfg), rho_train, cfg, "val", "id", 0.0)
    test = _realise(_draw_base(cfg["n_test"], rng, cfg), rho_train, cfg, "test_id", "id", 0.0)
    shift_base = _draw_base(cfg["n_shift"], rng, cfg)
    shifts = []
    for severity, rho in enumerate(cfg["rho_shift_sweep"], start=1):
        split = _realise(shift_base, rho, cfg, f"rho_{rho:.2f}", "rho_sweep", float(severity))
        shifts.append(eager(split))
    return TrackData(train, val, test, shifts, info={
        "rho_train": rho_train, "rho_shift_sweep": list(cfg["rho_shift_sweep"]),
        "spurious_features": spurious_feature_indices(cfg), "n_features":
        cfg["d_causal"] + cfg["d_spurious"] + cfg["d_noise"]})
