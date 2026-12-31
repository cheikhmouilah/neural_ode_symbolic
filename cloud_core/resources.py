"""Hardware detection, device resolution (CPU/CUDA), and safe resource planning.

STRICT SCIENTIFIC RULE:
This module NEVER alters scientific hyperparameters (learning rate, hidden width,
epochs, regularization lambda, Hill grid, seeds, splits, or solver tolerances).
It only tunes technical execution parameters (device placement, worker count,
checkpoint frequency, thread pinning, and OOM warnings).
"""

from __future__ import annotations

import os
import platform as _platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class HardwareProfile:
    os_name: str
    python_version: str
    cpu_count: int
    ram_total_gb: Optional[float]
    ram_available_gb: Optional[float]
    disk_free_gb: float
    torch_version: Optional[str]
    cuda_available: bool
    cuda_version: Optional[str]
    gpu_name: Optional[str]
    gpu_vram_total_gb: Optional[float]
    gpu_vram_free_gb: Optional[float]
    gpu_count: int
    mps_available: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ResourcePlan:
    device: str
    workers: int
    sergio_parallel: int
    torch_threads: int
    checkpoint_every_epochs: int
    enable_raw_erythroid: bool
    warnings: list[str]
    notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_ram_gb() -> tuple[Optional[float], Optional[float]]:
    """Detect total and available RAM using psutil if installed, else /proc/meminfo or OS fallback."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)
    except Exception:
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    vals[parts[0][:-1]] = int(parts[1])  # kB
            tot = vals.get("MemTotal")
            avail = vals.get("MemAvailable", vals.get("MemFree"))
            return (
                round(tot / (1024**2), 2) if tot else None,
                round(avail / (1024**2), 2) if avail else None,
            )
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024**3), 2),
                    round(stat.ullAvailPhys / (1024**3), 2),
                )
        except Exception:
            pass

    return None, None


def detect_hardware(disk_path: Optional[Path | str] = None) -> HardwareProfile:
    """Inspect CPU, RAM, disk, PyTorch, CUDA, and MPS availability."""
    target = Path(disk_path or Path.cwd())
    if not target.exists():
        target = target.parent if target.parent.exists() else Path.cwd()
    disk_free = round(shutil.disk_usage(str(target)).free / (1024**3), 2)
    ram_total, ram_avail = _detect_ram_gb()

    torch_ver = None
    cuda_ok = False
    cuda_ver = None
    gpu_name = None
    vram_tot = None
    vram_free = None
    gpu_count = 0
    mps_ok = False

    try:
        import torch

        torch_ver = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        cuda_ver = torch.version.cuda
        if cuda_ok:
            gpu_count = int(torch.cuda.device_count())
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_tot = round(props.total_memory / (1024**3), 2)
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                vram_free = round(free_b / (1024**3), 2)
            except Exception:
                vram_free = None
        if hasattr(torch.backends, "mps"):
            mps_ok = bool(torch.backends.mps.is_available())
    except Exception:
        pass

    return HardwareProfile(
        os_name=_platform.platform(),
        python_version=sys.version.split()[0],
        cpu_count=int(os.cpu_count() or 1),
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_free_gb=disk_free,
        torch_version=torch_ver,
        cuda_available=cuda_ok,
        cuda_version=cuda_ver,
        gpu_name=gpu_name,
        gpu_vram_total_gb=vram_tot,
        gpu_vram_free_gb=vram_free,
        gpu_count=gpu_count,
        mps_available=mps_ok,
    )


def resolve_device(requested: Optional[str] = None) -> str:
    """Resolve PyTorch device string from ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:N"``.

    Falls back to ``"cpu"`` safely with a warning if CUDA is requested but unavailable.
    Respects ``NEURAL_ODE_DEVICE`` environment variable when ``requested`` is None.
    """
    req = (requested or os.environ.get("NEURAL_ODE_DEVICE", "auto")).strip().lower()
    if req in {"", "cpu"}:
        return "cpu" if req == "cpu" else _auto_device()
    if req == "auto":
        return _auto_device()

    try:
        import torch

        if req.startswith("cuda"):
            if torch.cuda.is_available():
                if ":" in req:
                    idx = int(req.split(":", 1)[1])
                    if idx < torch.cuda.device_count():
                        return f"cuda:{idx}"
                    print(f"[resources] WARNING: {req} unavailable (count={torch.cuda.device_count()}), using cuda:0", flush=True)
                    return "cuda:0"
                return "cuda"
            print("[resources] WARNING: CUDA requested but unavailable; falling back to cpu", flush=True)
            return "cpu"
    except Exception:
        pass
    return "cpu"


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def configure_torch_threads(n_threads: Optional[int] = None) -> int:
    """Pin PyTorch intra-op threads deterministically without breaking subprocess parallelism."""
    val = n_threads
    if val is None:
        val = int(os.environ.get("NODE_THREADS", "1"))
    val = max(1, int(val))
    try:
        import torch

        torch.set_num_threads(val)
    except Exception:
        pass
    return val


def build_resource_plan(
    profile: Optional[HardwareProfile] = None,
    requested_device: Optional[str] = None,
    max_workers: Optional[int] = None,
    platform_name: str = "local",
) -> ResourcePlan:
    """Compute safe technical execution parameters WITHOUT changing scientific hyperparameters."""
    hw = profile or detect_hardware()
    device = resolve_device(requested_device)
    warnings: list[str] = []
    notes: list[str] = []

    # Worker count bounded by CPU cores and available RAM (~1.5 GB per worker for scRNA/scipy tasks)
    workers = max(1, hw.cpu_count - 1) if hw.cpu_count > 2 else 1
    if hw.ram_available_gb is not None:
        ram_cap = max(1, int(hw.ram_available_gb // 2.0))
        if ram_cap < workers:
            workers = ram_cap
            notes.append(f"Worker count capped to {workers} due to available RAM ({hw.ram_available_gb:.1f} GB).")
    if max_workers is not None:
        workers = max(1, min(workers, int(max_workers)))
    if platform_name == "oci" and (hw.ram_total_gb is None or hw.ram_total_gb <= 2.5):
        workers = 1
        warnings.append(
            "Low-RAM host detected (<=2.5 GB). Use prepared*.npz caches rather than raw erythroid .h5ad; "
            "enable swap if running SERGIO simulation."
        )

    sergio_parallel = 1 if (hw.ram_available_gb is None or hw.ram_available_gb < 6.0) else min(2, workers)
    enable_raw_erythroid = True
    if hw.ram_available_gb is not None and hw.ram_available_gb < 5.0:
        enable_raw_erythroid = False
        warnings.append(
            f"Available RAM ({hw.ram_available_gb:.1f} GB) is below 5 GB recommended for raw erythroid .h5ad "
            "preprocessing. Transfer prepared_erythroid.npz (1.55 MB) instead."
        )

    if hw.disk_free_gb < 2.0:
        warnings.append(f"Low free disk space ({hw.disk_free_gb:.1f} GB). Clean old checkpoints or disable PySR.")

    if device.startswith("cuda"):
        notes.append(
            f"CUDA active ({hw.gpu_name}, VRAM {hw.gpu_vram_total_gb} GB). "
            "Scientific note: for compact MLPs (~5K params), CPU parallelism across seeds may match or beat single-GPU runs."
        )
    else:
        notes.append("Running on CPU. All equations, dtypes, and solvers execute identically to the reference.")

    checkpoint_every = 25 if platform_name in {"kaggle", "colab"} else 50
    return ResourcePlan(
        device=device,
        workers=workers,
        sergio_parallel=sergio_parallel,
        torch_threads=1,
        checkpoint_every_epochs=checkpoint_every,
        enable_raw_erythroid=enable_raw_erythroid,
        warnings=warnings,
        notes=notes,
    )
