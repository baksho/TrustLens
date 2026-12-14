"""Resumable HTTP downloads with checksum verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
from pathlib import Path


def md5sum(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, dest: str | Path, md5: str | None = None, chunk: int = 1 << 22) -> Path:
    """Download ``url`` to ``dest``; resumes a partial ``.part`` file via HTTP Range."""
    import requests  # available on Colab; imported lazily

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, stream=True, headers=headers, timeout=60) as resp:
        if resp.status_code == 416:  # already complete
            pass
        else:
            resp.raise_for_status()
            mode = "ab" if resp.status_code == 206 else "wb"
            total = int(resp.headers.get("Content-Length", 0)) + (done if mode == "ab" else 0)
            written = done if mode == "ab" else 0
            with open(part, mode) as handle:
                for block in resp.iter_content(chunk_size=chunk):
                    handle.write(block)
                    written += len(block)
                    if total:
                        print(f"\r  {dest.name}: {written / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="")
            print()
    os.replace(part, dest)
    if md5 is not None:
        got = md5sum(dest)
        if got != md5:
            dest.unlink()
            raise RuntimeError(f"MD5 mismatch for {dest.name}: expected {md5}, got {got}. Re-run to retry.")
    return dest


def extract_members(archive: str | Path, out_dir: str | Path, wanted: set[str] | None = None) -> list[Path]:
    """Extract (optionally only some basenames of) a tar/tar.gz archive."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            base = os.path.basename(member.name)
            if wanted is not None and base not in wanted:
                continue
            target = out_dir / base
            if target.exists() and target.stat().st_size == member.size:
                extracted.append(target)
                continue
            src = tar.extractfile(member)
            tmp = target.with_suffix(target.suffix + ".tmp")
            with open(tmp, "wb") as handle:
                shutil.copyfileobj(src, handle, length=1 << 22)
            os.replace(tmp, target)
            extracted.append(target)
            print(f"  extracted {base}")
    return extracted


def local_copy(src: str | Path, local_dir: str | Path = "/content/trustlens_cache") -> Path:
    """Copy a file from Drive to the (fast) local runtime disk once per session."""
    src = Path(src)
    dst = Path(local_dir) / src.name
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst
