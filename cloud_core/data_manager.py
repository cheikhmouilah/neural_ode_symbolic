"""Portable dataset locator, downloader, and SHA-256 integrity verifier."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Optional

from .checkpoints import sha256_file
from .paths import ProjectPaths, get_paths


def resolve_dataset(
    filename: str,
    paths: Optional[ProjectPaths] = None,
    expected_sha256: Optional[str] = None,
) -> Optional[Path]:
    """Search writable data_dir, Kaggle input, Google Drive mounts, and repo caches for a file."""
    p = paths or get_paths()
    candidates: list[Path] = [p.data_dir / filename]
    for extra in p.extra_data_dirs:
        candidates.append(extra / filename)
        # Check one level nested (e.g., Gastrulation/erythroid_lineage.h5ad)
        for sub in ("Gastrulation", "BoneMarrow", "Pancreas", "DentateGyrus"):
            candidates.append(extra / sub / filename)
    candidates.append(p.repo_root / "real_data" / "results" / "real" / filename)
    candidates.append(p.repo_root / "real_data" / "data" / filename)
    candidates.append(p.repo_root / "data" / filename)

    for cand in candidates:
        if cand.is_file():
            if expected_sha256:
                if sha256_file(cand) == expected_sha256:
                    return cand
            else:
                return cand
    return None


def download_with_verify(
    url: str,
    dest_path: Path | str,
    expected_sha256: Optional[str] = None,
    tries: int = 3,
) -> Path:
    """Download a file atomically with retry and optional SHA-256 verification."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if not expected_sha256 or sha256_file(dest) == expected_sha256:
            return dest

    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(1, tries + 1):
        try:
            print(f"[data] Downloading {dest.name} (attempt {attempt}/{tries})...", flush=True)
            urllib.request.urlretrieve(url, str(part))
            if expected_sha256:
                got = sha256_file(part)
                if got != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch: expected {expected_sha256[:16]}..., got {got[:16]}...")
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            part.unlink(missing_ok=True)
            print(f"[data] Download attempt {attempt} failed: {exc}", flush=True)
            if attempt < tries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {url} -> {dest}: {last_err}")


def ensure_all_datasets(paths: Optional[ProjectPaths] = None, allow_download: bool = True) -> dict[str, str]:
    """Locate or download all datasets declared in ``datasets.json`` with SHA-256 checks."""
    p = paths or get_paths(create=True)
    manifest = json.loads(p.datasets_manifest.read_text(encoding="utf-8"))
    resolved: dict[str, str] = {}
    for key, info in manifest.items():
        fname = Path(info["file"]).name
        sha = info.get("sha256")
        found = resolve_dataset(fname, paths=p, expected_sha256=sha)
        if found is None and allow_download:
            found = download_with_verify(info["url"], p.data_dir / fname, expected_sha256=sha)
        if found is not None:
            resolved[key] = str(found)
        else:
            resolved[key] = "MISSING"
    return resolved
