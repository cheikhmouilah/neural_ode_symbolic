"""Structured logging and unique experiment run identifiers."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional


def make_run_id(chain: str, tag: str, seed: Optional[int] = None, config_sha: Optional[str] = None) -> str:
    """Create a deterministic, traceable run identifier (without overwriting unrelated runs)."""
    parts = [chain, tag]
    if seed is not None:
        parts.append(f"s{seed}")
    if config_sha:
        parts.append(str(config_sha)[:8])
    raw = "_".join(parts)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in raw)
    return safe


def short_config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


class ExperimentLogger:
    """Logs messages simultaneously to console, plain-text log, and structured JSONL."""

    def __init__(self, logs_dir: Path | str, run_id: str, echo: bool = True):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.echo = echo
        self.text_path = self.logs_dir / f"{run_id}.log"
        self.jsonl_path = self.logs_dir / f"{run_id}.jsonl"

    def _ts(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def log(self, message: str, level: str = "INFO", metrics: Optional[dict[str, Any]] = None) -> None:
        ts = self._ts()
        line = f"[{ts}] [{level}] [{self.run_id}] {message}"
        if self.echo:
            print(line, flush=True)
        with open(self.text_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        record = {"utc": ts, "level": level, "run_id": self.run_id, "message": message}
        if metrics:
            record["metrics"] = metrics
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def event(self, name: str, payload: dict[str, Any]) -> None:
        self.log(name, level="EVENT", metrics=payload)

    def error(self, message: str) -> None:
        self.log(message, level="ERROR")
        sys.stderr.flush()
