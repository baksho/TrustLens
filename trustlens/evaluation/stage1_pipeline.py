"""Stage 1 output pipeline: per (track, seed) compute and cache, for every
evaluation split, the member logits and all Stage-1 + activation signals.

Resumability: one ``.npz`` per split under
``artifacts/outputs/<track>/seed<s>/stage1/splits/``; finished splits are
skipped on re-run, so a disconnect loses at most one split of work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from trustlens.data.base import LazySplit
from trustlens.evaluation.inference import predict
from trustlens.evaluation.signals import ActivationSignalModel, confidence_signals, fit_temperature
from trustlens.training.trainer import load_trained
from trustlens.utils.checkpointing import atomic_save_npz, load_npz
from trustlens.utils.seeding import derive_seed


def stage1_dir(track, seed: int) -> Path:
    return track.output_dir(seed) / "stage1"


def load_members(track, seed: int, device) -> list[torch.nn.Module]:
    return [load_trained(track.build_model(seed, m), track.ckpt_dir(seed, m), device)
            for m in range(track.ensemble_members)]


def _prep(track, seed, data, members, device, log) -> tuple[np.ndarray, np.ndarray, ActivationSignalModel]:
    out = stage1_dir(track, seed)
    prep_path, det_path = out / "prep.npz", out / "activation_detectors.npz"
    ev = track.cfg.evaluation
    layers = track.feature_layers
    if prep_path.exists() and det_path.exists():
        prep = load_npz(prep_path)
        return prep["temperatures"], prep["at_bound"], ActivationSignalModel.load(det_path, layers)
    log("[stage1] fitting temperatures on val and activation detectors on train features")
    temps, bounds = [], []
    for m in members:
        val_logits = predict(m, data.val, device, ev.batch_size, ev.amp)["logits"]
        ts = fit_temperature(val_logits, data.val.y.numpy(), tuple(ev.temperature_bounds))
        temps.append(ts.temperature_)
        bounds.append(ts.at_bound_)
    n_max = int(ev.mahalanobis_max_train_samples)
    idx = np.arange(len(data.train))
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(derive_seed(seed, "maha_subset")).choice(idx, n_max, replace=False))
    tr = predict(members[0], data.train, device, ev.batch_size, ev.amp, layers=layers, index=idx)
    det = ActivationSignalModel(layers).fit({l: tr[f"feat/{l}"] for l in layers}, data.train.y.numpy()[idx])
    out.mkdir(parents=True, exist_ok=True)
    det.save(det_path)
    atomic_save_npz(prep_path, temperatures=np.array(temps), at_bound=np.array(bounds))
    return np.array(temps), np.array(bounds), det


def compute_split_outputs(track, seed, lazy: LazySplit, members, temps, det, device) -> dict:
    ev = track.cfg.evaluation
    split = lazy.load()
    layers = track.feature_layers
    member_logits, feats = [], None
    for i, m in enumerate(members):
        res = predict(m, split, device, ev.batch_size, ev.amp, layers=layers if i == 0 else None)
        member_logits.append(res["logits"])
        if i == 0:
            feats = {l: res[f"feat/{l}"] for l in layers}
    member_logits = np.stack(member_logits)
    sig = confidence_signals(member_logits, float(temps[0]))
    sig.update(det.signals(feats))
    y = split.y.numpy()
    arrays = {"y": y, "member_logits": member_logits.astype(np.float32),
              "pred": member_logits[0].argmax(1), "correct": member_logits[0].argmax(1) == y,
              "family": np.array(lazy.family), "severity": np.array(np.nan if lazy.severity is None else lazy.severity)}
    arrays.update({f"sig/{k}": v.astype(np.float64) for k, v in sig.items()})
    arrays.update({f"meta/{k}": np.asarray(v) for k, v in split.meta.items()})
    return arrays


def run_stage1_outputs(track, seed: int, device, log: Callable[[str], None] = print,
                       recompute: bool = False) -> list[str]:
    data = track.load_data(seed)
    members = load_members(track, seed, device)
    temps, _, det = _prep(track, seed, data, members, device, log)
    split_dir = stage1_dir(track, seed) / "splits"
    names = []
    lazies = [LazySplit("val", "id_val", None, lambda: data.val)] + list(data.eval_splits())
    for lazy in lazies:
        path = split_dir / f"{lazy.name}.npz"
        names.append(lazy.name)
        if path.exists() and not recompute:
            continue
        arrays = compute_split_outputs(track, seed, lazy, members, temps, det, device)
        atomic_save_npz(path, **arrays)
        log(f"[stage1] seed {seed}: {lazy.name} acc={arrays['correct'].mean():.3f}")
    return names


def load_split(track, seed: int, name: str) -> dict:
    path = stage1_dir(track, seed) / "splits" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the Stage-1 outputs notebook first")
    raw = load_npz(path)
    out = {"y": raw["y"], "member_logits": raw["member_logits"], "pred": raw["pred"],
           "correct": raw["correct"].astype(bool), "family": str(raw["family"]),
           "severity": float(raw["severity"]), "name": name,
           "signals": {k[4:]: v for k, v in raw.items() if k.startswith("sig/")},
           "meta": {k[5:]: v for k, v in raw.items() if k.startswith("meta/")}}
    return out


def available_splits(track, seed: int) -> list[str]:
    d = stage1_dir(track, seed) / "splits"
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []


def load_prep(track, seed: int) -> dict:
    return load_npz(stage1_dir(track, seed) / "prep.npz")
