"""Locations of code, data, checkpoints and results.

On Colab everything persistent lives under the project folder on Google
Drive (default ``/content/drive/MyDrive/TrustLens``) so that a disconnected
runtime can resume. Locally the project root is used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "artifacts" / "data"

    @property
    def checkpoints(self) -> Path:
        return self.root / "artifacts" / "checkpoints"

    @property
    def outputs(self) -> Path:
        """Cached model outputs and per-sample signal tables."""
        return self.root / "artifacts" / "outputs"

    @property
    def results(self) -> Path:
        return self.root / "artifacts" / "results"

    @property
    def ledger(self) -> Path:
        return self.results / "ledger"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def mlruns(self) -> Path:
        # Not under artifacts/: MLflow's file store fails to find runs whose path
        # contains an "artifacts" directory component (observed with mlflow 3.18).
        return self.root / "mlruns"

    def ensure(self) -> "ProjectPaths":
        for p in (self.data, self.checkpoints, self.outputs, self.results,
                  self.ledger, self.figures, self.reports, self.mlruns):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: str | Path | None = None) -> ProjectPaths:
    """Resolve the project root: explicit arg > $TRUSTLENS_ROOT > code root."""
    if root is None:
        root = os.environ.get("TRUSTLENS_ROOT", PROJECT_ROOT)
    return ProjectPaths(Path(root)).ensure()
