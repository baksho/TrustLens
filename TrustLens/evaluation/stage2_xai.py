"""Stage 2 XAI audit pipeline: Integrated Gradients + feature ablation, with
faithfulness (deletion / insertion vs random attribution), completeness and
stability checks, and per-sample explanation-derived signals for Stage 3.

Which samples: for every seed, a fixed random subset (``xai.n_xai``) of the
val split, the ID test split and each H1 shift split (CIFAR: 200 samples per
corruption at severities 3 and 5). Target class = prediction of member 0.

Resumable at chunk granularity:
  artifacts/outputs/<track>/seed<s>/stage2_xai/<split>/chunk_<i>.npz -> <split>.npz
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from trustlens.data.base import Split, TrackData
from trustlens.explainability.faithfulness import deletion_insertion_auc, random_scores
from trustlens.explainability.feature_ablation import feature_ablation
from trustlens.explainability.integrated_gradients import integrated_gradients
from trustlens.explainability.stability import attribution_entropy, cosine_rows, spearman_rows, top_mass
from trustlens.explainability.units import ImageUnits, TabularUnits, TokenUnits, UnitSpec
from trustlens.training.trainer import load_trained
from trustlens.utils.checkpointing import atomic_save_npz, load_npz
from trustlens.utils.seeding import derive_seed, torch_generator

XAI_SIGNALS = ["xai_ig_entropy", "xai_ig_top_mass", "xai_ig_instability", "xai_ig_completeness_gap",
               "xai_abl_max_drop", "xai_ig_abl_disagreement"]


def make_units(track, data: TrackData) -> UnitSpec:
    xc = track.cfg.xai
    if track.modality == "tabular":
        x = data.train.inputs["x"].float()
        return TabularUnits(x.mean(0), x.std(0), float(xc.stability_noise))
    if track.modality == "image":
        _, _, h, w = data.train.inputs["x"].shape
        return ImageUnits(h, w, int(xc.patch_size), float(xc.stability_noise))
    if track.name == "synthetic_sequence":
        from trustlens.data.synthetic_sequence import FIRST_FILLER, PAD, TOK_A, TOK_B, TRIG_0, TRIG_1
        nf = int(track.cfg.data.n_fillers)
        return TokenUnits(PAD, "last", float(xc.stability_token_frac), (FIRST_FILLER, FIRST_FILLER + nf),
                          (TOK_A, TOK_B, TRIG_0, TRIG_1))
    return TokenUnits(track.baseline_token, "lengths", float(xc.stability_token_frac), None)


def xai_plan(track, seed: int, data: TrackData) -> list[tuple[str, Callable[[], Split], np.ndarray]]:
    """[(split name, loader, indices)] explained for this seed."""
    xc = track.cfg.xai
    plan = []

    def pick(name, n_total, n):
        rng = np.random.default_rng(derive_seed(seed, "xai_subset", name))
        return np.sort(rng.choice(n_total, size=min(n, n_total), replace=False))

    if track.name == "cifar10_resnet18":
        n_id = int(xc.n_xai_id)
        plan.append(("val", lambda: data.val, pick("val", len(data.val), n_id)))
        plan.append(("test_id", lambda: data.test, pick("test_id", len(data.test), n_id)))
        for lazy in data.shifts:
            if lazy.severity in [float(s) for s in xc.h1_severities]:
                n_total = len(data.test)
                plan.append((lazy.name, lazy.load, pick(lazy.name, n_total, int(xc.n_xai_per_corruption))))
        return plan
    n = int(xc.n_xai)
    plan.append(("val", lambda: data.val, pick("val", len(data.val), n)))
    plan.append(("test_id", lambda: data.test, pick("test_id", len(data.test), n)))
    wanted = set(track.h1_shift_splits.values())
    for lazy in data.shifts:
        if lazy.name in wanted:
            split = lazy.load()
            plan.append((lazy.name, (lambda s=split: s), pick(lazy.name, len(split), n)))
    return plan


def _gt_spurious_mass(track, data: TrackData, split: Split, idx: np.ndarray, units_ig: torch.Tensor,
                      valid: torch.Tensor) -> np.ndarray | None:
    a = torch.where(valid, units_ig.abs(), torch.zeros_like(units_ig)).cpu().numpy()
    total = a.sum(1) + 1e-12
    if track.name == "synthetic_tabular":
        return a[:, data.info["spurious_features"]].sum(1) / total
    if track.name == "synthetic_sequence":
        pos = split.meta["trigger_pos"][idx]
        return a[np.arange(len(a)), pos] / total
    return None


def explain_chunk(model, track, data, split: Split, idx: np.ndarray, units: UnitSpec, device,
                  gen_seed: int) -> dict[str, np.ndarray]:
    xc = track.cfg.xai
    t_idx = torch.as_tensor(idx, dtype=torch.long)
    inputs = {k: v[t_idx.to(v.device)].to(device) for k, v in split.inputs.items()}
    if track.modality == "image" and inputs["x"].dtype == torch.uint8:
        inputs["x"] = inputs["x"].float() / 255.0
    with torch.no_grad():
        target = model(**inputs).float().argmax(1)
    gen = torch_generator(gen_seed, device=device)
    ig = integrated_gradients(model, inputs, target, units, int(xc.ig_steps), int(xc.ig_internal_batch_size))
    valid = units.valid(inputs)
    u_ig = ig["units"]
    u_abl = feature_ablation(model, inputs, target, units).float()
    pert = units.perturb(inputs, gen)
    u_pert = integrated_gradients(model, pert, target, units, int(xc.ig_steps), int(xc.ig_internal_batch_size))["units"]
    f_ig = deletion_insertion_auc(model, inputs, target, units, u_ig, int(xc.n_deletion_steps))
    f_abl = deletion_insertion_auc(model, inputs, target, units, u_abl, int(xc.n_deletion_steps))
    rand_del, rand_ins = [], []
    for _ in range(int(xc.n_random_orders)):
        f_r = deletion_insertion_auc(model, inputs, target, units, random_scores(units, inputs, gen),
                                     int(xc.n_deletion_steps))
        rand_del.append(f_r["deletion_auc"])
        rand_ins.append(f_r["insertion_auc"])
    v_np = valid.cpu().numpy()
    rho_ig_abl = spearman_rows(u_ig.cpu().numpy(), u_abl.cpu().numpy(), v_np)
    rho_stab = spearman_rows(u_ig.cpu().numpy(), u_pert.cpu().numpy(), v_np)
    out = {
        "index": idx.astype(np.int64),
        "target": target.cpu().numpy(),
        "xai_ig_entropy": attribution_entropy(u_ig, valid).cpu().numpy(),
        "xai_ig_top_mass": top_mass(u_ig, valid).cpu().numpy(),
        "xai_ig_instability": (1 - cosine_rows(u_ig, u_pert, valid)).cpu().numpy(),
        "xai_ig_completeness_gap": ig["completeness_gap"].cpu().numpy(),
        "xai_abl_max_drop": torch.where(valid, u_abl, torch.full_like(u_abl, -1e9)).max(1).values.cpu().numpy(),
        "xai_ig_abl_disagreement": 1 - np.nan_to_num(rho_ig_abl, nan=0.0),
        "stability_spearman": rho_stab,
        "ig_abl_spearman": rho_ig_abl,
        "del_auc_ig": f_ig["deletion_auc"].cpu().numpy(), "ins_auc_ig": f_ig["insertion_auc"].cpu().numpy(),
        "del_auc_abl": f_abl["deletion_auc"].cpu().numpy(), "ins_auc_abl": f_abl["insertion_auc"].cpu().numpy(),
        "del_auc_rand": torch.stack(rand_del).mean(0).cpu().numpy(),
        "ins_auc_rand": torch.stack(rand_ins).mean(0).cpu().numpy(),
        "units_ig": u_ig.cpu().numpy().astype(np.float16),
        "units_abl": u_abl.cpu().numpy().astype(np.float16),
        "valid": v_np,
    }
    gt = _gt_spurious_mass(track, data, split, idx, u_ig, valid)
    if gt is not None:
        out["gt_spurious_mass_ig"] = gt
    return {k: np.asarray(v) for k, v in out.items()}


def xai_dir(track, seed: int) -> Path:
    return track.output_dir(seed) / "stage2_xai"


def run_stage2_xai(track, seed: int, device, log: Callable[[str], None] = print, chunk_size: int | None = None) -> None:
    data = track.load_data(seed)
    model = load_trained(track.build_model(seed, 0), track.ckpt_dir(seed, 0), device)
    units = make_units(track, data)
    chunk = chunk_size or int(track.cfg.xai.get("chunk_size", 256))
    for name, loader, idx in xai_plan(track, seed, data):
        final = xai_dir(track, seed) / f"{name}.npz"
        if final.exists():
            continue
        split = loader()
        parts = []
        for c, start in enumerate(range(0, len(idx), chunk)):
            cpath = xai_dir(track, seed) / name / f"chunk_{c:04d}.npz"
            if cpath.exists():
                parts.append(load_npz(cpath))
                continue
            arrays = explain_chunk(model, track, data, split, idx[start:start + chunk], units, device,
                                   derive_seed(seed, "xai", name, c))
            atomic_save_npz(cpath, **arrays)
            parts.append(arrays)
            log(f"[xai] seed {seed} {name}: chunk {c + 1}/{int(np.ceil(len(idx) / chunk))}")
        merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        atomic_save_npz(final, **merged)
        log(f"[xai] seed {seed} {name}: done ({len(idx)} samples)")


def load_xai(track, seed: int, name: str) -> dict[str, np.ndarray] | None:
    path = xai_dir(track, seed) / f"{name}.npz"
    return load_npz(path) if path.exists() else None
