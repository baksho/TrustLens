"""Execute notebooks headlessly in order (used for the CPU smoke test).

    TRUSTLENS_SMOKE=1 python scripts/execute_notebooks.py [--out DIR] [name_substring ...]
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("only", nargs="*")
ap.add_argument("--out", default=str(ROOT / "smoke_run" / "executed_notebooks"))
a = ap.parse_args()
os.environ.setdefault("TRUSTLENS_ROOT", str(ROOT))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    if a.only and not any(s in nb_path.name for s in a.only):
        continue
    t0 = time.time()
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, out / nb_path.name)
    print(f"OK {nb_path.name} ({time.time() - t0:.0f}s)", flush=True)
