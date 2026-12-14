"""M1: core imports without optional extras; checkpoint + JSON safety; exact resume."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from trustlens.utils.checkpointing import atomic_save_npz, atomic_torch_save, atomic_write_json, json_safe, load_npz, load_torch, read_json

ROOT = Path(__file__).resolve().parents[1]


def test_core_import_without_extras():
    code = ("import sys; sys.modules['captum']=None; sys.modules['transformer_lens']=None; "
            "sys.modules['sae_lens']=None; sys.modules['mlflow']=None; "
            "import trustlens.calibration.metrics, trustlens.uncertainty.selective_prediction, "
            "trustlens.robustness.subgroups, trustlens.evaluation.statistics; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_json_safe_nan_and_numpy(tmp_path):
    obj = {"a": float("nan"), "b": np.float32(1.5), "c": np.arange(3), "d": [np.inf, -np.inf], "e": np.bool_(True)}
    atomic_write_json(obj, tmp_path / "x.json")
    back = read_json(tmp_path / "x.json")
    assert back == {"a": None, "b": 1.5, "c": [0, 1, 2], "d": [None, None], "e": True}
    json.loads((tmp_path / "x.json").read_text())   # strict JSON


def test_checkpoint_round_trip(tmp_path):
    m = torch.nn.Linear(4, 3)
    atomic_torch_save({"m": m.state_dict(), "step": 7}, tmp_path / "s.pt")
    st = load_torch(tmp_path / "s.pt")
    assert st["step"] == 7 and all(torch.equal(st["m"][k], m.state_dict()[k]) for k in st["m"])
    atomic_save_npz(tmp_path / "a.npz", x=np.arange(5.0))
    assert np.array_equal(load_npz(tmp_path / "a.npz")["x"], np.arange(5.0))


def _toy_split(n=600, d=6, seed=0):
    from trustlens.data.base import Split
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    y = (x[:, 0] + 0.3 * torch.randn(n, generator=g) > 0).long()
    return Split("train", {"x": x}, y)


def test_exact_resume_equals_uninterrupted(tmp_path):
    """Kill-and-resume (mid-epoch) gives bit-identical weights to an uninterrupted run."""
    from trustlens.models.vision_and_tabular import MLP
    from trustlens.training.trainer import TrainConfig, train_model
    tr = _toy_split()
    base = dict(epochs=3, batch_size=64, optimizer="adamw", lr=1e-2, weight_decay=1e-4, scheduler="cosine",
                ckpt_every_minutes=1000)
    dev = torch.device("cpu")

    def fresh():
        torch.manual_seed(123)
        return MLP(6, 2, (32, 32), dropout=0.2)

    m1 = fresh()
    h1 = train_model(m1, tr, None, TrainConfig.from_dict(base), tmp_path / "a", 5, dev, log=lambda *_: None)
    assert h1["completed"]
    m2 = fresh()
    cfg = TrainConfig.from_dict({**base, "max_steps_this_session": 7})   # 10 steps/epoch -> stops mid-epoch
    sessions = 0
    while True:
        sessions += 1
        m2 = fresh()                      # new process: fresh model object, state comes from disk
        h2 = train_model(m2, tr, None, cfg, tmp_path / "b", 5, dev, log=lambda *_: None)
        if h2.get("completed"):
            break
    assert sessions > 2
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k


def test_config_inheritance_and_smoke_override():
    from trustlens.session import load_track_config
    c = load_track_config("synthetic_tabular", smoke=False)
    assert c.seeds == [0, 1, 2, 3, 4] and c.ensemble_members == 3 and c.training.epochs == 30
    s = load_track_config("synthetic_tabular", smoke=True)
    assert s.seeds == [0, 1] and s.training.epochs == 8 and s.training.optimizer == "adamw"
