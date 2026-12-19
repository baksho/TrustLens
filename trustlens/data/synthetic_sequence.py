"""Synthetic token-sequence task with a known spurious trigger token.

Each sequence has ``seq_len`` content tokens followed by a CLS token; the
classifier reads the CLS position.

  * Causal rule: ``n_ab`` positions hold token A or B; y_clean = 1 if
    count(A) > count(B) (n_ab is odd). Label noise flips y with prob eta, so a
    model using only the causal rule tops out at ~(1 - eta) accuracy.
  * Spurious trigger: one extra position holds TRIG_1 if attribute a = 1, else
    TRIG_0. a agrees with the (observed) label with probability (1 + rho) / 2.
    At rho_train = 0.95 the trigger is more predictive than the causal rule,
    so the model is expected to learn the shortcut.
  * All other positions hold filler tokens.

The trigger position is stored in ``meta['trigger_pos']`` (ground truth for
explanation and patching experiments). Shift splits are coupled across rho as
in the tabular task: same sequences, only the trigger token changes.
"""

from __future__ import annotations

import numpy as np
import torch

from trustlens.data.base import Split, TrackData, eager, rho_to_alignment
from trustlens.utils.seeding import derive_seed

# Vocabulary layout
PAD, CLS, TOK_A, TOK_B, TRIG_0, TRIG_1 = 0, 1, 2, 3, 4, 5
FIRST_FILLER = 6


def vocab_size(cfg) -> int:
    return FIRST_FILLER + cfg["n_fillers"]


def _draw_base(n: int, rng: np.random.Generator, cfg) -> dict:
    L, n_ab = cfg["seq_len"], cfg["n_ab"]
    tokens = rng.integers(FIRST_FILLER, FIRST_FILLER + cfg["n_fillers"], size=(n, L))
    # choose n_ab + 1 distinct positions per row: the first n_ab carry A/B, the last the trigger
    order = np.argsort(rng.random((n, L)), axis=1)
    ab_pos, trig_pos = order[:, :n_ab], order[:, n_ab]
    is_a = rng.random((n, n_ab)) < 0.5
    rows = np.arange(n)[:, None]
    tokens[rows, ab_pos] = np.where(is_a, TOK_A, TOK_B)
    y_clean = (is_a.sum(axis=1) * 2 > n_ab).astype(np.int64)
    flip = rng.random(n) < cfg["label_noise"]
    y = np.where(flip, 1 - y_clean, y_clean)
    return {"tokens": tokens, "trig_pos": trig_pos, "y": y, "y_clean": y_clean,
            "label_flipped": flip, "u": rng.random(n)}


def _realise(base: dict, rho: float, name: str, family: str, severity) -> Split:
    aligned = base["u"] < rho_to_alignment(rho, 2)
    attr = np.where(aligned, base["y"], 1 - base["y"])
    tokens = base["tokens"].copy()
    tokens[np.arange(len(tokens)), base["trig_pos"]] = np.where(attr == 1, TRIG_1, TRIG_0)
    tokens = np.concatenate([tokens, np.full((len(tokens), 1), CLS)], axis=1)
    meta = {
        "spurious_aligned": aligned.astype(bool),
        "group": (base["y"] * 2 + aligned.astype(int)).astype(np.int64),
        "trigger_pos": base["trig_pos"].astype(np.int64),
        "trigger_attr": attr.astype(np.int64),
        "y_clean": base["y_clean"].astype(np.int64),
        "label_flipped": base["label_flipped"].astype(bool),
        "rho": np.full(len(tokens), rho, dtype=np.float32),
    }
    return Split(name, {"tokens": torch.from_numpy(tokens.astype(np.int64))},
                 torch.from_numpy(base["y"].astype(np.int64)), meta, family=family,
                 severity=severity, info={"rho": rho})


def flip_trigger(tokens: torch.Tensor, trigger_pos: np.ndarray) -> torch.Tensor:
    """Counterfactual input: same sequence with the trigger token flipped."""
    out = tokens.clone()
    rows = torch.arange(len(out))
    pos = torch.as_tensor(trigger_pos, dtype=torch.long)
    cur = out[rows, pos]
    out[rows, pos] = torch.where(cur == TRIG_1, torch.tensor(TRIG_0), torch.tensor(TRIG_1))
    return out


def make_sequence_data(seed: int, cfg) -> TrackData:
    rng = np.random.default_rng(derive_seed(seed, "synthetic_sequence_data"))
    rho_train = cfg["rho_train"]
    train = _realise(_draw_base(cfg["n_train"], rng, cfg), rho_train, "train", "id", 0.0)
    val = _realise(_draw_base(cfg["n_val"], rng, cfg), rho_train, "val", "id", 0.0)
    test = _realise(_draw_base(cfg["n_test"], rng, cfg), rho_train, "test_id", "id", 0.0)
    shift_base = _draw_base(cfg["n_shift"], rng, cfg)
    shifts = [eager(_realise(shift_base, rho, f"rho_{rho:.2f}", "rho_sweep", float(sev)))
              for sev, rho in enumerate(cfg["rho_shift_sweep"], start=1)]
    return TrackData(train, val, test, shifts, info={
        "rho_train": rho_train, "rho_shift_sweep": list(cfg["rho_shift_sweep"]),
        "vocab_size": vocab_size(cfg), "n_ctx": cfg["seq_len"] + 1, "pad_token": PAD})
