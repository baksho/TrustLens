"""One-call setup used at the top of every notebook.

    from trustlens.session import open_track
    S = open_track("synthetic_tabular", notebook="stage1_02_...")
    S.track, S.ledger, S.device, S.paths, S.cfg

Set the environment variable TRUSTLENS_SMOKE=1 (or pass smoke=True) to apply
configs/smoke/* overrides: tiny data, 2 seeds, CPU-friendly. Smoke runs write to
a separate artifacts root so they never mix with real results.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from trustlens.utils.config import Config, load_config
from trustlens.utils.ledger import Ledger
from trustlens.utils.paths import ProjectPaths, get_paths
from trustlens.utils.seeding import get_device

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_DIR / "configs"
ALL_TRACKS = ["synthetic_tabular", "synthetic_sequence", "colored_mnist", "cifar10_resnet18", "civilcomments_gpt2"]


@dataclass
class Session:
    cfg: Config
    paths: ProjectPaths
    track: object
    ledger: Ledger
    device: object
    smoke: bool


def is_smoke(smoke: bool | None = None) -> bool:
    return bool(int(os.environ.get("TRUSTLENS_SMOKE", "0"))) if smoke is None else smoke


def load_track_config(track_name: str, smoke: bool | None = None, overrides: dict | None = None) -> Config:
    files = []
    if is_smoke(smoke):
        files = [CONFIG_DIR / "smoke" / "smoke_common.yaml", CONFIG_DIR / "smoke" / f"smoke_{track_name}.yaml"]
    cfg = load_config(CONFIG_DIR / f"track_{track_name}.yaml", override_files=files, overrides=overrides)
    cfg["smoke"] = is_smoke(smoke)
    return cfg


def session_paths(smoke: bool | None = None) -> ProjectPaths:
    paths = get_paths()
    if is_smoke(smoke):
        paths = ProjectPaths(paths.root / "smoke_run")
    paths.ensure()
    return paths


def open_track(track_name: str, notebook: str = "", smoke: bool | None = None, overrides: dict | None = None,
               mlflow: bool = True) -> Session:
    from trustlens.tracks.base import get_track
    cfg = load_track_config(track_name, smoke, overrides)
    paths = session_paths(smoke)
    track = get_track(cfg, paths)
    ledger = Ledger(paths.ledger, track.name, notebook=notebook, config_fingerprint=cfg.fingerprint(),
                    mlflow_dir=paths.mlruns if mlflow else None)
    return Session(cfg, paths, track, ledger, get_device(), is_smoke(smoke))
