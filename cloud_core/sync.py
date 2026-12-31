"""Result, checkpoint, and figure synchronization via SHA-256-verified bundles.

Designed for transferring experiments between Kaggle, Google Colab, Oracle Cloud,
and Local workstations without committing large binaries or checkpoints to GitHub.
"""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path
from typing import Iterable, Optional

from .checkpoints import atomic_json_dump, sha256_file
from .config import get_git_commit


def _archive_path(f: Path, base: Path) -> str:
    """Compute a collision-free relative archive path (handles files outside ``base``)."""
    if f.is_relative_to(base):
        return f.relative_to(base).as_posix()
    # Preserve immediate parent folder name to avoid collisions (e.g., multiple checkpoints/*/latest.pt)
    parent = f.parent.name
    return f"external/{parent}/{f.name}" if parent else f"external/{f.name}"


def build_manifest(
    root: Path | str,
    files: Iterable[Path],
    metadata: Optional[dict] = None,
) -> dict:
    """Compute a SHA-256 integrity manifest for a collection of files under ``root``."""
    base = Path(root).resolve()
    entries = []
    seen_arc: set[str] = set()
    for f in sorted(set(Path(x).resolve() for x in files)):
        if not f.is_file():
            continue
        rel = _archive_path(f, base)
        if rel in seen_arc:
            # Disambiguate rare parent+name collision outside base
            stem_idx = 2
            while f"{rel}.{stem_idx}" in seen_arc:
                stem_idx += 1
            rel = f"{rel}.{stem_idx}"
        seen_arc.add(rel)
        entries.append(
            {
                "path": rel,
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }
        )
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(base),
        "n_files": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "metadata": metadata or {},
        "files": entries,
    }


def export_bundle(
    source_dirs: list[Path | str],
    output_tar_gz: Path | str,
    base_dir: Optional[Path | str] = None,
    exclude_globs: Optional[list[str]] = None,
    metadata: Optional[dict] = None,
) -> tuple[Path, dict]:
    """Pack results, checkpoints, figures, logs, and a SHA-256 manifest into a ``.tar.gz`` bundle."""
    excludes = exclude_globs or ["*.h5ad", "*.tmp*", "*.part", "__pycache__/*"]
    base = Path(base_dir).resolve() if base_dir else Path(source_dirs[0]).resolve()
    collected: list[Path] = []
    for d in source_dirs:
        dp = Path(d).resolve()
        if not dp.exists():
            continue
        if dp.is_file():
            collected.append(dp)
            continue
        for f in dp.rglob("*"):
            if not f.is_file():
                continue
            rel = _archive_path(f, base)
            if any(f.match(pat) or Path(rel).match(pat) for pat in excludes):
                continue
            collected.append(f)

    manifest = build_manifest(base, collected, metadata=metadata)
    path_map = {}
    seen_arc: set[str] = set()
    for f in sorted(set(collected)):
        arc = _archive_path(f, base)
        if arc in seen_arc:
            stem_idx = 2
            while f"{arc}.{stem_idx}" in seen_arc:
                stem_idx += 1
            arc = f"{arc}.{stem_idx}"
        seen_arc.add(arc)
        path_map[f] = arc

    out = Path(output_tar_gz).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_tmp = out.with_suffix(".manifest.json")
    atomic_json_dump(manifest, manifest_tmp)

    with tarfile.open(out, "w:gz") as tf:
        tf.add(manifest_tmp, arcname="MANIFEST.json")
        for f, arcname in path_map.items():
            tf.add(f, arcname=arcname)

    manifest_tmp.unlink(missing_ok=True)
    return out, manifest


def verify_manifest(target_dir: Path | str, manifest_path: Optional[Path | str] = None) -> dict:
    """Verify extracted files against ``MANIFEST.json`` SHA-256 digests."""
    base = Path(target_dir).resolve()
    mp = Path(manifest_path) if manifest_path else base / "MANIFEST.json"
    if not mp.exists():
        return {"ok": False, "error": f"Manifest not found: {mp}", "missing": [], "mismatched": []}

    manifest = json.loads(mp.read_text(encoding="utf-8"))
    missing, mismatched = [], []
    for entry in manifest.get("files", []):
        fp = base / entry["path"]
        if not fp.exists():
            missing.append(entry["path"])
        elif sha256_file(fp) != entry["sha256"]:
            mismatched.append(entry["path"])

    ok = not missing and not mismatched
    return {
        "ok": ok,
        "n_checked": len(manifest.get("files", [])),
        "missing": missing,
        "mismatched": mismatched,
        "git_commit": manifest.get("git_commit"),
    }


def import_bundle(bundle_tar_gz: Path | str, dest_dir: Path | str, verify: bool = True) -> dict:
    """Safely extract a ``.tar.gz`` bundle and verify SHA-256 checksums."""
    bundle = Path(bundle_tar_gz).resolve()
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    with tarfile.open(bundle, "r:gz") as tf:
        for member in tf.getmembers():
            # Prevent path traversal attacks
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Unsafe archive member path blocked: {member.name}")
        tf.extractall(path=dest)

    if verify:
        return verify_manifest(dest)
    return {"ok": True, "verified": False, "dest": str(dest)}
