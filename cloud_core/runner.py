"""Unified portable experiment runner wrapping the original scientific scripts cleanly."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from .checkpoints import is_job_complete
from .logging_utils import ExperimentLogger, make_run_id
from .paths import ProjectPaths, get_paths
from .resources import build_resource_plan, detect_hardware


def _build_env(device: str, torch_threads: int = 1) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": str(torch_threads),
            "MKL_NUM_THREADS": str(torch_threads),
            "OPENBLAS_NUM_THREADS": str(torch_threads),
            "NUMEXPR_NUM_THREADS": str(torch_threads),
            "NUMBA_NUM_THREADS": str(torch_threads),
            "NODE_THREADS": str(torch_threads),
            "NEURAL_ODE_DEVICE": device,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    return env


def run_script_job(
    name: str,
    script_args: list[str],
    cwd: Path | str,
    expected_output: Optional[Path | str] = None,
    paths: Optional[ProjectPaths] = None,
    device: Optional[str] = None,
    force: bool = False,
    timeout: Optional[int] = None,
) -> dict:
    """Execute a scientific script as an isolated subprocess with skip-if-done & logging."""
    p = paths or get_paths(create=True)
    hw = detect_hardware(p.work_root)
    plan = build_resource_plan(hw, requested_device=device, platform_name=p.platform)
    logger = ExperimentLogger(p.logs_dir, make_run_id("job", name))

    if expected_output and not force and is_job_complete(expected_output):
        logger.log(f"Skipping completed job (output exists: {expected_output})")
        return {"name": name, "status": "skipped", "output": str(expected_output), "seconds": 0.0}

    cmd = [sys.executable, "-u"] + script_args
    env = _build_env(plan.device, torch_threads=plan.torch_threads)
    logger.log(f"Starting job on device={plan.device}: {' '.join(script_args)}")
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        elapsed = round(time.time() - t0, 2)
        with open(logger.text_path, "a", encoding="utf-8") as fh:
            fh.write(proc.stdout or "")
            fh.write(proc.stderr or "")
        ok = proc.returncode == 0 and (expected_output is None or Path(expected_output).exists())
        status = "ok" if ok else "failed"
        logger.event("job_finished", {"status": status, "returncode": proc.returncode, "seconds": elapsed})
        return {
            "name": name,
            "status": status,
            "returncode": proc.returncode,
            "seconds": elapsed,
            "output": str(expected_output) if expected_output else None,
            "tail": ((proc.stdout or "") + (proc.stderr or ""))[-600:],
        }
    except subprocess.TimeoutExpired:
        elapsed = round(time.time() - t0, 2)
        logger.error(f"Job timed out after {elapsed}s")
        return {"name": name, "status": "timeout", "returncode": -1, "seconds": elapsed}
