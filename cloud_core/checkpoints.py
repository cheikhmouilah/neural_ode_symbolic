"""Atomic checkpointing, interrupted training resumption, and job completion guards."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np


def atomic_json_dump(obj: Any, path: Path | str, indent: int = 2) -> Path:
    """Write JSON atomically via temporary file + os.replace to prevent partial writes on disconnect."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")

    def _default(o: Any):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return float(o)

    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, default=_default, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return p


def load_json_safe(path: Path | str, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def atomic_npz_save(path: Path | str, arrays: dict[str, Any]) -> Path:
    """Write compressed NPZ atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **{k: np.array(v) for k, v in arrays.items()})
    os.replace(tmp, p)
    return p


def atomic_torch_save(payload: dict[str, Any], path: Path | str) -> Path:
    """Write a PyTorch checkpoint atomically."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, p)
    return p


def is_job_complete(output_path: Path | str, required_keys: Optional[list[str]] = None) -> bool:
    """Check whether a JSON experiment output exists, is non-empty, valid, and has required keys."""
    p = Path(output_path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    data = load_json_safe(p)
    if not isinstance(data, dict):
        return False
    if required_keys and not all(k in data for k in required_keys):
        return False
    return True


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointManager:
    """Manages mid-training checkpoints and an experiment status ledger."""

    def __init__(self, checkpoint_dir: Path | str, run_id: str):
        self.root = Path(checkpoint_dir)
        self.run_id = run_id
        self.run_dir = self.root / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.run_dir / "metadata.json"

    def model_checkpoint_path(self, name: str = "latest") -> Path:
        return self.run_dir / f"{name}.pt"

    def save_training_state(
        self,
        model,
        optimizer,
        epoch: int,
        best_val: float,
        best_state: Optional[dict],
        extra: Optional[dict[str, Any]] = None,
        name: str = "latest",
    ) -> Path:
        """Persist complete training state for exact resumption across session restarts."""
        import torch

        cpu_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        cpu_best_state = (
            {k: v.detach().cpu().clone() for k, v in best_state.items()}
            if best_state is not None
            else None
        )
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "epoch": int(epoch),
            "best_val": float(best_val),
            "model_state_dict": cpu_model_state,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "best_state_dict": cpu_best_state,
            "torch_rng_state": torch.get_rng_state(),
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "extra": extra or {},
        }
        if torch.cuda.is_available():
            try:
                payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        path = atomic_torch_save(payload, self.model_checkpoint_path(name))
        atomic_json_dump(
            {
                "run_id": self.run_id,
                "status": "in_progress",
                "epoch": int(epoch),
                "best_val": float(best_val),
                "checkpoint": path.name,
                "saved_utc": payload["saved_utc"],
                "extra": extra or {},
            },
            self.meta_path,
        )
        return path

    def load_training_state(
        self,
        model,
        optimizer=None,
        map_location: str = "cpu",
        name: str = "latest",
    ) -> Optional[dict[str, Any]]:
        """Restore checkpoint state if present; returns payload dict or None."""
        import torch

        ckpt = self.model_checkpoint_path(name)
        if not ckpt.exists():
            return None
        payload = torch.load(str(ckpt), map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "torch_rng_state" in payload and payload["torch_rng_state"] is not None:
            try:
                torch.set_rng_state(payload["torch_rng_state"].cpu())
            except Exception:
                pass
        if torch.cuda.is_available() and payload.get("cuda_rng_state_all") is not None:
            try:
                torch.cuda.set_rng_state_all([s.cpu() for s in payload["cuda_rng_state_all"]])
            except Exception:
                pass
        return payload

    def mark_completed(self, result_path: Optional[Path | str] = None, metrics: Optional[dict] = None) -> None:
        meta = load_json_safe(self.meta_path, {}) or {}
        meta.update(
            {
                "run_id": self.run_id,
                "status": "completed",
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "result_path": str(result_path) if result_path else None,
                "metrics": metrics or {},
            }
        )
        atomic_json_dump(meta, self.meta_path)
