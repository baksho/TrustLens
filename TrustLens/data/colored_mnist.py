"""Colored MNIST (10 classes) with a colour shortcut.

Each digit is painted with one of 10 colours. In train/val/ID-test the colour
equals the label's colour with probability rho + (1 - rho)/10 (rho_train =
0.95), otherwise a uniformly random *other* colour. Observed labels carry
symmetric label noise eta (default 0.1) so that colour (~0.955) is more
predictive than digit shape (~0.9): a standard shortcut setting.

Shift splits recolour the *same* MNIST test digits with rho swept down to 0
(colour independent of label). Images are stored as uint8 (N, 3, 28, 28);
models convert to float in [0, 1].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from trustlens.data.base import Split, TrackData, eager, rho_to_alignment
from trustlens.utils.seeding import derive_seed

PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
], dtype=np.float32) / 255.0


def load_mnist_arrays(data_dir: str | Path, fake: bool = False, fake_n: int = 3000):
    """Return (train_x uint8 [N,28,28], train_y, test_x, test_y)."""
    if fake:
        rng = np.random.default_rng(0)
        templates = rng.random((10, 28, 28)) > 0.7

        def make(n):
            y = rng.integers(0, 10, n)
            x = (templates[y] ^ (rng.random((n, 28, 28)) > 0.93)).astype(np.uint8) * 255
            return x, y
        tx, ty = make(fake_n)
        vx, vy = make(fake_n // 3)
        return tx, ty, vx, vy
    from torchvision.datasets import MNIST  # lazy: torchvision only needed for this track
    train = MNIST(str(data_dir), train=True, download=True)
    test = MNIST(str(data_dir), train=False, download=True)
    return (train.data.numpy(), train.targets.numpy(), test.data.numpy(), test.targets.numpy())


def _noisy_labels(y: np.ndarray, eta: float, rng: np.random.Generator) -> np.ndarray:
    flip = rng.random(len(y)) < eta
    other = (y + rng.integers(1, 10, len(y))) % 10
    return np.where(flip, other, y)


def _colourise(gray: np.ndarray, y_obs: np.ndarray, u: np.ndarray, other: np.ndarray,
               rho: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    aligned = u < rho_to_alignment(rho, 10)
    colour_id = np.where(aligned, y_obs, (y_obs + other) % 10)
    rgb = PALETTE[colour_id]                                   # (n, 3)
    img = gray[:, None, :, :].astype(np.float32) * rgb[:, :, None, None]
    return np.clip(img, 0, 255).astype(np.uint8), aligned, colour_id


def make_colored_mnist_data(seed: int, cfg, data_dir: str | Path) -> TrackData:
    train_x, train_y, test_x, test_y = load_mnist_arrays(data_dir, fake=cfg.get("fake_data", False))
    rng = np.random.default_rng(derive_seed(seed, "colored_mnist"))
    n_val = cfg["n_val"] if not cfg.get("fake_data", False) else len(train_x) // 6
    perm = np.random.default_rng(0).permutation(len(train_x))  # fixed train/val split
    tr_idx, va_idx = perm[n_val:], perm[:n_val]
    eta, rho_train = cfg["label_noise"], cfg["rho_train"]

    def build(gray, y_clean, rho, name, family, severity, u=None, other=None, y_obs=None):
        n = len(gray)
        y_obs = _noisy_labels(y_clean, eta, rng) if y_obs is None else y_obs
        u = rng.random(n) if u is None else u
        other = rng.integers(1, 10, n) if other is None else other
        img, aligned, colour = _colourise(gray, y_obs, u, other, rho)
        meta = {"spurious_aligned": aligned, "colour": colour.astype(np.int64),
                "y_clean": y_clean.astype(np.int64),
                "group": (y_obs * 2 + aligned.astype(int)).astype(np.int64),
                "rho": np.full(n, rho, dtype=np.float32)}
        return Split(name, {"x": torch.from_numpy(img)}, torch.from_numpy(y_obs.astype(np.int64)),
                     meta, family=family, severity=severity, info={"rho": rho}), (u, other, y_obs)

    train, _ = build(train_x[tr_idx], train_y[tr_idx], rho_train, "train", "id", 0.0)
    val, _ = build(train_x[va_idx], train_y[va_idx], rho_train, "val", "id", 0.0)
    # Split MNIST test into an ID-test half and a shift half (disjoint digits).
    tperm = np.random.default_rng(1).permutation(len(test_x))
    half = len(test_x) // 2
    id_idx, sh_idx = tperm[:half], tperm[half:]
    test, _ = build(test_x[id_idx], test_y[id_idx], rho_train, "test_id", "id", 0.0)
    shifts, coupling = [], None
    for sev, rho in enumerate(cfg["rho_shift_sweep"], start=1):
        if coupling is None:
            split, coupling = build(test_x[sh_idx], test_y[sh_idx], rho, f"rho_{rho:.2f}", "rho_sweep", float(sev))
        else:
            split, _ = build(test_x[sh_idx], test_y[sh_idx], rho, f"rho_{rho:.2f}", "rho_sweep", float(sev),
                             u=coupling[0], other=coupling[1], y_obs=coupling[2])
        shifts.append(eager(split))
    return TrackData(train, val, test, shifts, info={
        "rho_train": rho_train, "rho_shift_sweep": list(cfg["rho_shift_sweep"]), "label_noise": eta})
