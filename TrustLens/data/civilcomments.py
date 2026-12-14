"""CivilComments (WILDS v1.0) for the GPT-2 track.

Data: the WILDS archive ``civilcomments_v1.0.tar.gz`` (URL taken from the
``wilds`` package source), read directly with pandas so the outdated ``wilds``
dependency stack is not needed. Label: toxicity >= 0.5. Identity attributes:
the 8 WILDS identity columns (>= 0.5) and ``identity_any``.

Splits (all disjoint):
  * train: random subsample of the official train split (``train_subset``,
    default 50,000; set to "full" for all ~270k comments).
  * val:   random subsample of the official val split (temperature scaling,
    combiner fitting in the secondary protocol).
  * test_id: random subsample of half of the official test split (ID).
  * shifts, drawn from the other half of the official test split ("pool"):
      - ``identity_subpopulation``: comments mentioning any identity
        (official WILDS-style subgroup shift; worst-group metrics),
      - ``phi_<m>``: rho-controlled resamples. Marginals P(toxic) and
        P(identity) are kept at their train values while the phi correlation
        between identity mention and toxicity is set to m * phi_train for m in
        ``phi_multipliers`` (1.0 = train-like, 0 = independent, < 0 = reversed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from trustlens.data.base import Split, TrackData, eager
from trustlens.data.download import download_file, extract_members
from trustlens.utils.checkpointing import atomic_save_npz, load_npz
from trustlens.utils.seeding import derive_seed

CIVIL_URL = ("https://huggingface.co/datasets/pangwei/wilds-civilcomments/resolve/"
             "9f6125cf264d61ea1ea19937f430900077b6bdfb/civilcomments_v1.0.tar.gz")
IDENTITY_VARS = ["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]
CSV_NAME = "all_data_with_identities.csv"


def prepare_civilcomments(data_dir: str | Path) -> Path:
    out = Path(data_dir) / "civilcomments"
    csv = out / CSV_NAME
    if csv.exists():
        return csv
    tar = download_file(CIVIL_URL, out / "civilcomments_v1.0.tar.gz")
    extract_members(tar, out, {CSV_NAME})
    return csv


def load_civil_frame(data_dir: str | Path, fake: bool = False) -> pd.DataFrame:
    if fake:
        rng = np.random.default_rng(0)
        n = 6000
        words = ["good", "bad", "nice", "awful", "people", "idea", "stupid", "great", "muslim", "gay", "black", "christian"]
        text = [" ".join(rng.choice(words, rng.integers(5, 20))) for _ in range(n)]
        ident = np.array(["muslim" in t or "gay" in t or "black" in t or "christian" in t for t in text])
        tox = np.array([("bad" in t or "stupid" in t or "awful" in t) for t in text]).astype(float)
        df = pd.DataFrame({"comment_text": text, "toxicity": tox,
                           "split": rng.choice(["train", "val", "test"], n, p=[.6, .1, .3])})
        for v in IDENTITY_VARS:
            df[v] = (ident & (rng.random(n) < 0.3)).astype(float)
        df["identity_any"] = ident.astype(float)
        return df
    df = pd.read_csv(prepare_civilcomments(data_dir), index_col=0)
    return df


def tokenize_texts(texts: list[str], tokenizer, max_len: int, bos_id: int, pad_id: int,
                   batch: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """GPT-2 BPE tokens with a leading BOS, right-padded. Returns (tokens, lengths).

    Right padding is safe with a causal model: positions up to the last real
    token never attend to the padding after it.
    """
    tokens = np.full((len(texts), max_len), pad_id, dtype=np.int32)
    lengths = np.zeros(len(texts), dtype=np.int32)
    for start in range(0, len(texts), batch):
        chunk = [str(t) for t in texts[start:start + batch]]
        enc = tokenizer(chunk, add_special_tokens=False, truncation=True, max_length=max_len - 1)["input_ids"]
        for i, ids in enumerate(enc):
            row = [bos_id] + list(ids)
            tokens[start + i, :len(row)] = row
            lengths[start + i] = len(row)
    return tokens, lengths


def _phi(t: np.ndarray, a: np.ndarray) -> float:
    return float(np.corrcoef(t.astype(float), a.astype(float))[0, 1])


def _phi_resample(pool: pd.DataFrame, n: int, p_tox: float, p_id: float, phi: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Sample n rows with given marginals and phi correlation (without replacement)."""
    sd = np.sqrt(p_tox * (1 - p_tox) * p_id * (1 - p_id))
    p11 = p_tox * p_id + phi * sd
    lo, hi = max(0.0, p_tox + p_id - 1), min(p_tox, p_id)
    clipped = not (lo <= p11 <= hi)
    p11 = float(np.clip(p11, lo, hi))
    cells = {(1, 1): p11, (0, 1): p_id - p11, (1, 0): p_tox - p11, (0, 0): 1 - p_tox - p_id + p11}
    chosen, achieved = [], {}
    for (tox, ide), p in cells.items():
        k = int(round(p * n))
        idx = np.flatnonzero((pool["y"].values == tox) & (pool["identity"].values == ide))
        if k > len(idx):
            raise RuntimeError(f"phi resample needs {k} rows in cell toxic={tox}, identity={ide} "
                               f"but the pool has {len(idx)}. Lower n_shift.")
        chosen.append(rng.choice(idx, size=k, replace=False))
        achieved[f"cell_{tox}{ide}"] = k
    sel = np.concatenate(chosen)
    rng.shuffle(sel)
    return sel, {"phi_target": phi, "phi_clipped_to_feasible": clipped,
                 "phi_achieved": _phi(pool["y"].values[sel], pool["identity"].values[sel]), **achieved}


def make_civil_data(seed: int, cfg, data_dir: str | Path, tokenizer, cache_dir: str | Path) -> TrackData:
    fake = cfg.get("fake_data", False)
    df = load_civil_frame(data_dir, fake=fake).reset_index(drop=True)
    df["y"] = (df["toxicity"].values >= 0.5).astype(np.int64)
    df["identity"] = (df["identity_any"].values >= 0.5).astype(np.int64)
    for v in IDENTITY_VARS:
        df[v] = (df[v].fillna(0).values >= 0.5).astype(np.int64)

    # Tokenise once, cache on Drive.
    max_len = int(cfg["max_len"])
    cache = Path(cache_dir) / f"civil_tokens_len{max_len}{'_fake' if fake else ''}.npz"
    if cache.exists():
        arr = load_npz(cache)
    else:
        bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        tok, lens = tokenize_texts(df["comment_text"].astype(str).tolist(), tokenizer, max_len, bos, bos)
        atomic_save_npz(cache, tokens=tok, lengths=lens)
        arr = {"tokens": tok, "lengths": lens}
    tokens, lengths = arr["tokens"], arr["lengths"]

    split_col = df["split"].astype(str).values
    rng = np.random.default_rng(derive_seed(seed, "civil_splits"))
    fixed = np.random.default_rng(12345)  # test ID/pool partition is fixed across seeds
    tr_all = np.flatnonzero(split_col == "train")
    va_all = np.flatnonzero(split_col == "val")
    te_all = fixed.permutation(np.flatnonzero(split_col == "test"))
    te_id_all, pool_idx = te_all[: len(te_all) // 2], te_all[len(te_all) // 2:]

    def take(idx_all, n, r):
        if n in (None, "full") or int(n) >= len(idx_all):
            return np.sort(idx_all)
        return np.sort(r.choice(idx_all, size=int(n), replace=False))

    tr = take(tr_all, cfg["train_subset"], rng)
    va = take(va_all, cfg["n_val"], fixed)
    te = take(te_id_all, cfg["n_test"], fixed)

    def mk(idx, name, family="id", severity=0.0, info=None):
        meta = {v: df[v].values[idx] for v in IDENTITY_VARS}
        meta["identity"] = df["identity"].values[idx]
        meta["group"] = (df["identity"].values[idx] * 2 + df["y"].values[idx]).astype(np.int64)
        meta["row"] = idx.astype(np.int64)
        return Split(name, {"tokens": torch.from_numpy(tokens[idx].astype(np.int64)),
                            "lengths": torch.from_numpy(lengths[idx].astype(np.int64))},
                     torch.from_numpy(df["y"].values[idx]), meta, family=family,
                     severity=severity, info=info or {})

    train, val, test = mk(tr, "train"), mk(va, "val"), mk(te, "test_id")
    p_tox = float(df["y"].values[tr].mean())
    p_id = float(df["identity"].values[tr].mean())
    phi_train = _phi(df["y"].values[tr], df["identity"].values[tr])

    pool = df.iloc[pool_idx][["y", "identity"]].reset_index(drop=True)
    shifts = []
    ident_rows = pool_idx[pool["identity"].values == 1]
    sub = take(ident_rows, cfg["n_shift"], fixed)
    shifts.append(eager(mk(sub, "identity_subpopulation", "civil_subgroup", None,
                           {"description": "comments mentioning any identity"})))
    sweep_rng = np.random.default_rng(derive_seed(seed, "civil_phi"))
    for sev, mult in enumerate(cfg["phi_multipliers"], start=1):
        sel, info = _phi_resample(pool, int(cfg["n_shift"]), p_tox, p_id, mult * phi_train, sweep_rng)
        shifts.append(eager(mk(pool_idx[sel], f"phi_{mult:+.2f}", "civil_phi", float(sev),
                               dict(info, multiplier=mult))))
    return TrackData(train, val, test, shifts, info={
        "p_toxic_train": p_tox, "p_identity_train": p_id, "phi_train": phi_train,
        "n_train": len(tr), "max_len": max_len})
