"""Small pandas views of the ledger for notebook output cells."""

from __future__ import annotations

import fnmatch

import pandas as pd


def agg_table(ledger, pattern: str, strip: str = "") -> pd.DataFrame:
    """Rows for every ``agg/<key>`` whose key matches the glob ``pattern``: mean, sd, n_seeds."""
    rows = []
    for k, e in ledger.all().items():
        if not k.startswith("agg/"):
            continue
        rest = k[4:]
        if not fnmatch.fnmatch(rest, pattern):
            continue
        v = e["value"]
        rows.append({"metric": rest.replace(strip, "") if strip else rest, "mean": v.get("mean"),
                     "sd": v.get("sd"), "n_seeds": v.get("n_seeds")})
    df = pd.DataFrame(rows, columns=["metric", "mean", "sd", "n_seeds"])
    return df.sort_values("metric").reset_index(drop=True).round(4)


def values(ledger, pattern: str) -> pd.DataFrame:
    """Non-aggregated ledger entries matching a glob (e.g. decisions, milestones)."""
    rows = [{"key": k, "value": e["value"], "notebook": e.get("notebook"), "time": e.get("time")}
            for k, e in ledger.all().items() if fnmatch.fnmatch(k, pattern)]
    return pd.DataFrame(rows, columns=["key", "value", "notebook", "time"]).sort_values("key").reset_index(drop=True)


def stage1_overview(ledger, splits: list[str]) -> pd.DataFrame:
    """One row per split: accuracy, raw/TS ECE, NLL, drop, error-AUROC of MSP and Mahalanobis."""
    all_ = ledger.all()

    def m(key):
        e = all_.get(f"agg/{key}")
        return None if e is None else e["value"].get("mean")
    rows = []
    for s in splits:
        rows.append({"split": s, "accuracy": m(f"robustness/{s}/accuracy"),
                     "drop_pts": m(f"robustness/{s}/accuracy_drop_pts"),
                     "ece_raw": m(f"confidence/{s}/raw/ece"), "ece_ts": m(f"confidence/{s}/ts/ece"),
                     "nll_ts": m(f"confidence/{s}/ts/nll"),
                     "err_auroc_msp": m(f"confidence/{s}/error_detection/msp/error_auroc"),
                     "err_auroc_maha": m(f"confidence/{s}/error_detection/maha_penultimate/error_auroc")})
    return pd.DataFrame(rows).round(4)


def training_summary(track) -> pd.DataFrame:
    """Final validation metrics of every (seed, member) checkpoint of a track."""
    from trustlens.utils.checkpointing import load_torch
    rows = []
    for seed in track.seeds:
        for m in range(track.ensemble_members):
            p = track.ckpt_dir(seed, m) / "train_state.pt"
            if not p.exists():
                rows.append({"seed": seed, "member": m, "status": "not started"})
                continue
            h = load_torch(p)["history"]
            last = h["epochs"][-1] if h["epochs"] else {}
            rows.append({"seed": seed, "member": m, "status": "done" if h.get("completed") else "in progress",
                         "epochs_done": len(h["epochs"]), "val_acc": last.get("val_acc"),
                         "val_loss": last.get("val_loss"),
                         "train_minutes": round(sum(e["seconds"] for e in h["epochs"]) / 60, 1)})
    return pd.DataFrame(rows)
