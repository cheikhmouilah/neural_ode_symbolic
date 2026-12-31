"""Centralized platform configuration loader (keeps PREREGISTRATION configs untouched)."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any, Optional

from .paths import ProjectPaths, detect_platform, get_paths


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two dictionaries without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dicts(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_git_commit(repo_root: Optional[Path | str] = None) -> Optional[str]:
    """Return current git HEAD commit hash if available."""
    cwd = str(repo_root) if repo_root else None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0:
            return res.stdout.strip() or None
    except Exception:
        pass
    return None


def load_platform_config(
    platform: Optional[str] = None,
    paths: Optional[ProjectPaths] = None,
) -> dict[str, Any]:
    """Load platform execution config from ``configs/platforms/<platform>.json``."""
    plat = (platform or detect_platform()).lower()
    p = paths or get_paths(platform=plat)
    cfg_path = p.repo_root / "configs" / "platforms" / f"{plat}.json"
    if not cfg_path.exists():
        cfg_path = p.repo_root / "configs" / "platforms" / "local.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "platform": plat,
        "device": "auto",
        "max_workers": None,
        "checkpoint_every_epochs": 50,
        "enable_pysr": False,
        "storage_note": "default fallback config",
    }
