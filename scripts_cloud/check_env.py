#!/usr/bin/env python3
"""Portable environment & hardware diagnostic CLI (works on Local, Kaggle, Colab, OCI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloud_core import build_resource_plan, detect_hardware, get_paths, load_platform_config


def main() -> int:
    paths = get_paths()
    hw = detect_hardware(paths.work_root)
    pcfg = load_platform_config(paths.platform, paths)
    plan = build_resource_plan(
        hw,
        requested_device=pcfg.get("device", "auto"),
        max_workers=pcfg.get("max_workers"),
        platform_name=paths.platform,
    )
    report = {
        "platform": paths.platform,
        "paths": paths.to_dict(),
        "hardware": hw.to_dict(),
        "resource_plan": plan.to_dict(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
