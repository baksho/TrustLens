"""A *track* = one (dataset, shift, model family) combination. Every notebook
works through this interface, so adding a track never touches the audits.

Tracks (configs/track_*.yaml):
  synthetic_tabular   MLP on a 2-group spurious-feature tabular task (rho sweep)
  synthetic_sequence  tiny Transformer (TransformerLens) on a trigger-token task
  colored_mnist       small CNN on 10-class Colored MNIST (rho sweep)
  cifar10_resnet18    ResNet-18 on CIFAR-10, shift = CIFAR-10-C (15 x 5)
  civilcomments_gpt2  GPT-2 small (partly frozen) on CivilComments (subgroup + phi sweep)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch.nn as nn

from trustlens.data.base import TrackData
from trustlens.training.trainer import TrainConfig
from trustlens.utils.config import Config
from trustlens.utils.paths import ProjectPaths


class Track:
    name: str = "base"
    modality: str = "tabular"        # "tabular" | "image" | "tokens"
    input_key: str = "x"
    uses_transformer_lens: bool = False

    def __init__(self, cfg: Config, paths: ProjectPaths):
        self.cfg = cfg
        self.paths = paths
        self._data_cache: dict[int, TrackData] = {}

    # ---- data ------------------------------------------------------------
    def prepare_data(self) -> None:
        """Download / build anything needed on disk (idempotent)."""

    def _make_data(self, seed: int) -> TrackData:
        raise NotImplementedError

    def load_data(self, seed: int) -> TrackData:
        if seed not in self._data_cache:
            self._data_cache.clear()          # keep at most one seed in memory
            self._data_cache[seed] = self._make_data(seed)
        return self._data_cache[seed]

    # ---- model -----------------------------------------------------------
    @property
    def n_classes(self) -> int:
        return int(self.cfg.model.n_classes)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        raise NotImplementedError

    def augment(self):
        return None

    @property
    def train_config(self) -> TrainConfig:
        return TrainConfig.from_dict(dict(self.cfg.training))

    @property
    def seeds(self) -> list[int]:
        return list(self.cfg.seeds)

    @property
    def ensemble_members(self) -> int:
        return int(self.cfg.get("ensemble_members", 1))

    @staticmethod
    def run_seed(seed: int, member: int) -> int:
        return seed * 1000 + member

    def ckpt_dir(self, seed: int, member: int) -> Path:
        return self.paths.checkpoints / self.name / f"seed{seed}" / f"member{member}"

    def output_dir(self, seed: int) -> Path:
        return self.paths.outputs / self.name / f"seed{seed}"

    # ---- feature layers used for internal-activation signals --------------
    @property
    def feature_layers(self) -> list[str]:
        return list(self.cfg.signals.feature_layers)

    # ---- hypotheses config -------------------------------------------------
    @property
    def h1_shift_splits(self) -> dict[str, str]:
        return dict(self.cfg.hypotheses.h1_shift_splits)

    @property
    def h2_families(self) -> list[str]:
        return list(self.cfg.hypotheses.h2_families)


_REGISTRY: dict[str, type[Track]] = {}


def register(cls: type[Track]) -> type[Track]:
    _REGISTRY[cls.name] = cls
    return cls


def get_track(cfg: Config, paths: ProjectPaths) -> Track:
    # import for registration side effects
    from trustlens.tracks import implementations  # noqa: F401
    name = cfg.track
    if name not in _REGISTRY:
        raise KeyError(f"Unknown track '{name}'. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](cfg, paths)
