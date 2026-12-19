"""The results ledger: the single source of truth for every reported number.

Each track has one JSON file (``artifacts/results/ledger/<track>.json``)
mapping slash-separated keys to entries ``{"value", "notebook", "config",
"time"}``. Reports cite ledger keys, and the claims verifier re-checks every
cited number against the ledger. Entries are mirrored to MLflow when it is
installed (optional ``[track]`` extra); MLflow is never required to read
results back.
"""

from __future__ import annotations

import os
import re

import datetime as _dt
from pathlib import Path
from typing import Any

from trustlens.utils.checkpointing import atomic_write_json, json_safe, read_json

# Only summary keys are mirrored to MLflow (per-seed, per-split keys would be tens of thousands).
MLFLOW_MIRROR_PREFIXES = ("agg/", "hypotheses/", "milestones/")


class Ledger:
    def __init__(self, ledger_dir: str | Path, track: str, notebook: str = "",
                 config_fingerprint: str = "", mlflow_dir: str | Path | None = None):
        self.path = Path(ledger_dir) / f"{track}.json"
        self.track = track
        self.notebook = notebook
        self.config_fingerprint = config_fingerprint
        self._mlflow_dir = mlflow_dir
        self._mlflow = None

    # ---------------------------------------------------------------- reading
    def all(self) -> dict[str, dict]:
        return read_json(self.path, default={})

    def get(self, key: str, default: Any = None) -> Any:
        entry = self.all().get(key)
        return default if entry is None else entry["value"]

    def has(self, key: str) -> bool:
        return key in self.all()

    def keys(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self.all() if k.startswith(prefix))

    # ---------------------------------------------------------------- writing
    def log(self, key: str, value: Any) -> None:
        self.log_many({key: value})

    def log_many(self, values: dict[str, Any]) -> None:
        data = self.all()
        now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        for key, value in values.items():
            data[key] = {"value": json_safe(value), "notebook": self.notebook,
                         "config": self.config_fingerprint, "time": now}
        atomic_write_json(data, self.path)
        self._mirror_to_mlflow(values)

    def _mirror_to_mlflow(self, values: dict[str, Any]) -> None:
        if self._mlflow_dir is None:
            return
        try:
            import mlflow
        except ImportError:
            return
        try:
            if self._mlflow is None:
                d = Path(self._mlflow_dir).resolve()
                d.mkdir(parents=True, exist_ok=True)
                # File store (not SQLite): SQLite locking is unreliable on the Google Drive FUSE mount.
                os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
                os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
                mlflow.set_tracking_uri(d.as_uri())
                mlflow.set_experiment(f"trustlens_{self.track}")
                self._mlflow = mlflow
            numeric = {}
            for key, value in values.items():
                if not key.startswith(MLFLOW_MIRROR_PREFIXES):
                    continue
                if isinstance(value, dict) and isinstance(value.get("mean"), (int, float)):
                    value = value["mean"]  # aggregate entries: mirror the mean
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric[_mlflow_key(key)] = float(value)
            if numeric:
                # One MLflow run per Ledger instance (i.e. per notebook session).
                run_id = getattr(self, "_mlflow_run_id", None)
                with mlflow.start_run(run_id=run_id,
                                      run_name=None if run_id else _run_name(self.notebook)) as run:
                    self._mlflow_run_id = run.info.run_id
                    mlflow.log_metrics(numeric)
        except Exception as exc:  # MLflow is a mirror only; never fail a run
            print(f"[ledger] MLflow mirror skipped: {exc}")


def _run_name(notebook: str) -> str:
    """MLflow file-store run names must not contain path separators."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", notebook or "ledger")


def _mlflow_key(key: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. /")
    return "".join(c if c in allowed else "_" for c in key)[:250]
