"""Stage 2 mechanistic audit pipeline (Transformer tracks).

synthetic_sequence (ground truth known):
  * patching sweep over all heads + MLPs with (clean, trigger-flipped) pairs
    from the ID test split -> identified "spurious-trigger component" (M6 check)
  * per-sample mechanistic signals for every Stage-1 split: DLA of the
    identified component towards the predicted class, its share of the logit
    margin, and its output norm.

civilcomments_gpt2:
  * SAE signals (SAELens, layers in ``sae.hook_layers``) for every Stage-1 split
  * identity-term patching sweep (identity word -> neutral word, single-token
    swaps) and DLA signals of the identified component (exploratory analogue).

Everything is cached per seed under artifacts/outputs/<track>/seed<s>/stage2_mech/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from trustlens.evaluation.stage1_pipeline import available_splits
from trustlens.mechanistic.activation_cache import Component, all_components
from trustlens.mechanistic.circuit_analysis import direct_logit_attribution, identify_component, patching_sweep
from trustlens.training.trainer import load_trained
from trustlens.utils.checkpointing import atomic_save_npz, atomic_write_json, load_npz, read_json
from trustlens.utils.seeding import derive_seed


def mech_dir(track, seed: int) -> Path:
    return track.output_dir(seed) / "stage2_mech"


def _to_device(inputs: dict, device) -> dict:
    return {k: v.to(device) for k, v in inputs.items()}


def _batches(split, bs: int, device, index=None):
    idx_all = np.arange(len(split)) if index is None else np.asarray(index)
    for s in range(0, len(idx_all), bs):
        idx = torch.as_tensor(idx_all[s:s + bs], dtype=torch.long)
        yield _to_device({k: v[idx] for k, v in split.inputs.items()}, device)


# --------------------------------------------------------------------------- pairs
def sequence_pairs(track, data, seed: int, n: int) -> tuple[dict, dict]:
    from trustlens.data.synthetic_sequence import flip_trigger
    rng = np.random.default_rng(derive_seed(seed, "patch_pairs"))
    idx = np.sort(rng.choice(len(data.test), size=min(n, len(data.test)), replace=False))
    clean = data.test.inputs["tokens"][idx]
    corrupt = flip_trigger(clean, data.test.meta["trigger_pos"][idx])
    return {"tokens": clean}, {"tokens": corrupt}


def civil_identity_pairs(track, data, seed: int, n: int) -> tuple[dict, dict, dict]:
    """Single-token identity word -> neutral word swaps in ID-test comments."""
    tok = track.tokenizer()
    mc = track.cfg.mechanistic
    ident_ids = []
    for w in mc.identity_words:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            ident_ids.append(ids[0])
    neutral = tok.encode(mc.neutral_word, add_special_tokens=False)
    if len(neutral) != 1 or not ident_ids:
        raise RuntimeError("Identity/neutral words must be single tokens for patching")
    tokens, lengths = data.test.inputs["tokens"], data.test.inputs["lengths"]
    ident = torch.tensor(ident_ids)
    hit = torch.isin(tokens, ident)
    pos_valid = torch.arange(tokens.shape[1])[None, :] < lengths[:, None]
    hit &= pos_valid
    rows = torch.nonzero(hit.any(1)).flatten().numpy()
    rng = np.random.default_rng(derive_seed(seed, "civil_pairs"))
    rows = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
    first = hit[rows].float().argmax(1)
    clean = {"tokens": tokens[rows], "lengths": lengths[rows]}
    corrupt_tok = clean["tokens"].clone()
    corrupt_tok[torch.arange(len(rows)), first] = neutral[0]
    info = {"n_pairs": int(len(rows)), "identity_token_ids": ident_ids, "neutral_token_id": neutral[0]}
    return clean, {"tokens": corrupt_tok, "lengths": lengths[rows]}, info


# --------------------------------------------------------------------------- patching
def run_patching(track, seed: int, device, log: Callable[[str], None] = print) -> dict:
    path = mech_dir(track, seed) / "patching.json"
    done = read_json(path)
    if done is not None:
        return done
    data = track.load_data(seed)
    model = load_trained(track.build_model(seed, 0), track.ckpt_dir(seed, 0), device)
    mc = track.cfg.mechanistic
    info = {}
    if track.name == "synthetic_sequence":
        clean, corrupt = sequence_pairs(track, data, seed, int(mc.n_patching_pairs))
    else:
        clean, corrupt, info = civil_identity_pairs(track, data, seed, int(mc.n_patching_pairs))
    comps = all_components(model.tl)
    bs = 64 if track.name == "synthetic_sequence" else 16
    rec = patching_sweep(model, _to_device(clean, device), _to_device(corrupt, device), comps, bs)
    ident = identify_component(rec, float(mc.recovery_threshold))
    result = {"recovery_by_component": rec, **ident, **info}
    atomic_write_json(result, path)
    log(f"[mech] seed {seed}: identified {ident['component']} recovery={ident['recovery']:.3f} "
        f"matched mean={ident['matched_mean_recovery']:.3f} M6 pass={ident['m6_pass']}")
    return result


# --------------------------------------------------------------------------- signals
def run_mech_signals(track, seed: int, device, log: Callable[[str], None] = print,
                     splits: list[str] | None = None) -> None:
    data = track.load_data(seed)
    model = load_trained(track.build_model(seed, 0), track.ckpt_dir(seed, 0), device)
    patch = run_patching(track, seed, device, log)
    comp = Component.parse(patch["component"])
    out_dir = mech_dir(track, seed) / "signals"
    sae = None
    if track.name == "civilcomments_gpt2":
        sae = _sae_extractor(track, seed, data, model, device, log)
    names = splits or available_splits(track, seed)
    lookup = {"val": data.val, "test_id": data.test}
    lookup.update({l.name: l for l in data.shifts})
    bs = 256 if track.name == "synthetic_sequence" else int(track.cfg.evaluation.batch_size)
    for name in names:
        path = out_dir / f"{name}.npz"
        if path.exists() or name not in lookup:
            continue
        split = lookup[name] if not hasattr(lookup[name], "load") else lookup[name].load()
        parts = []
        for inputs in _batches(split, bs, device):
            sig = direct_logit_attribution(model, inputs, comp)
            if sae is not None:
                sig.update(sae.signals(model, inputs))
            parts.append(sig)
        merged = {f"sig/{k}": np.concatenate([p[k] for p in parts]) for k in parts[0]}
        atomic_save_npz(path, **merged)
        log(f"[mech] seed {seed}: signals for {name}")


def _sae_extractor(track, seed, data, model, device, log):
    from trustlens.mechanistic.sae_features import SAESignalExtractor, load_saes
    sc = track.cfg.sae
    layers = [int(l) for l in sc.hook_layers]
    if track.cfg.data.get("fake_data", False):
        from trustlens.tracks.fakes import RandomSAE
        saes = {L: RandomSAE(model.tl.cfg.d_model, 4 * model.tl.cfg.d_model, L).to(device) for L in layers}
    else:
        saes = load_saes(sc.release, layers, device)
    ext = SAESignalExtractor(saes, float(sc.rare_feature_frequency))
    freq_path = mech_dir(track, seed) / "sae_firing_frequency.npz"
    if freq_path.exists():
        f = load_npz(freq_path)
        ext.firing_freq = {L: torch.as_tensor(f[f"L{L}"]) for L in layers}
    else:
        log("[mech] estimating SAE feature firing frequencies on training tokens")
        ext.fit_frequencies(model, _batches(data.train, int(track.cfg.evaluation.batch_size), device),
                            int(sc.n_train_tokens_for_stats))
        atomic_save_npz(freq_path, **{f"L{L}": v.cpu().numpy() for L, v in ext.firing_freq.items()})
    return ext


def load_mech_signals(track, seed: int, name: str) -> dict[str, np.ndarray] | None:
    path = mech_dir(track, seed) / "signals" / f"{name}.npz"
    if not path.exists():
        return None
    return {k[4:]: v for k, v in load_npz(path).items()}
