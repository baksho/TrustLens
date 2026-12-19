"""CIFAR-10 (in-distribution) and CIFAR-10-C (corruption shift).

CIFAR-10-C (Hendrycks & Dietterich, 2019) is downloaded once from Zenodo
record 2535967 (``CIFAR-10-C.tar``, 2.9 GB, md5 56bf5dce...). Each
``<corruption>.npy`` holds 50,000 images: 10,000 test images per severity,
severity 1 first and 5 last; ``labels.npy`` holds the matching labels.
Only the 15 standard corruptions + labels are extracted and kept on Drive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from trustlens.data.base import LazySplit, Split, TrackData
from trustlens.data.download import download_file, extract_members, local_copy

CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def _to_chw(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def load_cifar10_arrays(data_dir: str | Path, fake: bool = False, fake_n: int = 2000):
    if fake:
        rng = np.random.default_rng(0)
        tmpl = rng.integers(0, 255, (10, 32, 32, 3))

        def make(n):
            y = rng.integers(0, 10, n)
            x = np.clip(tmpl[y] * 0.6 + rng.integers(0, 100, (n, 32, 32, 3)), 0, 255).astype(np.uint8)
            return x, y
        a, b = make(fake_n), make(fake_n // 2)
        return a[0], a[1], b[0], b[1]
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(str(data_dir), train=True, download=True)
    te = CIFAR10(str(data_dir), train=False, download=True)
    return tr.data, np.asarray(tr.targets), te.data, np.asarray(te.targets)


def prepare_cifar10c(data_dir: str | Path, corruptions: list[str] = CORRUPTIONS,
                     scratch_dir: str | Path = "/content/cifar10c_download") -> Path:
    """Download the tar to fast local disk, extract wanted .npy files to Drive.

    Re-running is safe: finished files are skipped, a partial download resumes.
    """
    out_dir = Path(data_dir) / "CIFAR-10-C"
    wanted = {f"{c}.npy" for c in corruptions} | {"labels.npy"}
    if all((out_dir / w).exists() for w in wanted):
        print("CIFAR-10-C already prepared:", out_dir)
        return out_dir
    tar_path = download_file(CIFAR10C_URL, Path(scratch_dir) / "CIFAR-10-C.tar", md5=CIFAR10C_MD5)
    extract_members(tar_path, out_dir, wanted)
    missing = [w for w in wanted if not (out_dir / w).exists()]
    if missing:
        raise RuntimeError(f"Missing after extraction: {missing}")
    return out_dir


def make_fake_cifar10c(data_dir: str | Path, test_x: np.ndarray, test_y: np.ndarray,
                       corruptions: list[str]) -> Path:
    """Tiny stand-in CIFAR-10-C (noise of growing strength) for offline tests."""
    out_dir = Path(data_dir) / "CIFAR-10-C-fake"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    np.save(out_dir / "labels.npy", np.tile(test_y, 5))
    for c in corruptions:
        if (out_dir / f"{c}.npy").exists():
            continue
        parts = [np.clip(test_x + rng.normal(0, 12 * s, test_x.shape), 0, 255).astype(np.uint8) for s in range(1, 6)]
        np.save(out_dir / f"{c}.npy", np.concatenate(parts))
    return out_dir


def make_cifar10_data(seed: int, cfg, data_dir: str | Path) -> TrackData:
    fake = cfg.get("fake_data", False)
    tr_x, tr_y, te_x, te_y = load_cifar10_arrays(data_dir, fake=fake)
    n_val = cfg["n_val"] if not fake else len(tr_x) // 10
    perm = np.random.default_rng(0).permutation(len(tr_x))  # fixed split across seeds
    va, tr = perm[:n_val], perm[n_val:]
    train = Split("train", {"x": _to_chw(tr_x[tr])}, torch.from_numpy(tr_y[tr].astype(np.int64)))
    val = Split("val", {"x": _to_chw(tr_x[va])}, torch.from_numpy(tr_y[va].astype(np.int64)))
    test = Split("test_id", {"x": _to_chw(te_x)}, torch.from_numpy(te_y.astype(np.int64)))
    corruptions = list(cfg.get("corruptions", CORRUPTIONS))
    c_dir = (make_fake_cifar10c(data_dir, te_x, te_y, corruptions) if fake
             else Path(data_dir) / "CIFAR-10-C")
    n_test = len(te_x)
    use_local = bool(cfg.get("copy_cifar10c_to_local_disk", True)) and not fake

    def loader(corruption: str, severity: int):
        def _load() -> Split:
            path = c_dir / f"{corruption}.npy"
            lab_path = c_dir / "labels.npy"
            if use_local:
                path, lab_path = local_copy(path), local_copy(lab_path)
            arr = np.load(path, mmap_mode="r")
            lo, hi = (severity - 1) * n_test, severity * n_test
            labels = np.load(lab_path)[lo:hi]
            return Split(f"{corruption}_s{severity}", {"x": _to_chw(np.asarray(arr[lo:hi]))},
                         torch.from_numpy(labels.astype(np.int64)),
                         meta={"corruption_id": np.full(n_test, corruptions.index(corruption))})
        return _load

    shifts = [LazySplit(f"{c}_s{s}", f"cifar10c/{c}", float(s), loader(c, s))
              for c in corruptions for s in range(1, 6)]
    return TrackData(train, val, test, shifts, info={"corruptions": corruptions, "classes": CLASSES})
