#!/usr/bin/env python3
"""CLI helper to export/import SHA-256-verified result & checkpoint bundles between platforms."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloud_core import export_bundle, get_paths, import_bundle, verify_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export results, checkpoints, figures, and logs to .tar.gz")
    p_exp.add_argument("--out", required=True, help="Output .tar.gz archive path")
    p_exp.add_argument("--include", nargs="*", default=None, help="Explicit directories/files to include")
    p_exp.add_argument("--note", default="", help="Optional experiment note stored in MANIFEST.json")

    p_imp = sub.add_parser("import", help="Extract and SHA-256 verify a .tar.gz bundle")
    p_imp.add_argument("--bundle", required=True, help="Input .tar.gz path")
    p_imp.add_argument("--dest", required=True, help="Destination directory")
    p_imp.add_argument("--no-verify", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify an extracted directory against its MANIFEST.json")
    p_ver.add_argument("--dir", required=True)

    args = ap.parse_args()
    paths = get_paths()

    if args.cmd == "export":
        default_dirs = [
            paths.repo_root / "project" / "results" / "phase1",
            paths.repo_root / "real_data" / "results" / "real",
            paths.repo_root / "synthetic" / "results" / "synth",
            paths.repo_root / "figures_article",
            paths.checkpoints_dir,
            paths.logs_dir,
        ]
        # Exclude huge raw h5ad and temporary files; keep prepared*.npz (<2 MB each)
        dirs = [Path(x) for x in args.include] if args.include else [d for d in default_dirs if d.exists()]
        out, manifest = export_bundle(
            dirs,
            args.out,
            base_dir=paths.repo_root if not args.include else paths.work_root,
            exclude_globs=["*.h5ad", "*.tmp*", "*.part", "__pycache__/*"],
            metadata={"platform": paths.platform, "note": args.note},
        )
        print(f"Bundle created: {out} ({manifest['n_files']} files, {manifest['total_bytes'] / 1e6:.2f} MB)")
        return 0

    if args.cmd == "import":
        res = import_bundle(args.bundle, args.dest, verify=not args.no_verify)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "verify":
        res = verify_manifest(args.dir)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
