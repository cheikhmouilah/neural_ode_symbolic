"""Portable pathlib-based path resolution across Local, Kaggle, Colab, and OCI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def detect_platform() -> str:
    """Detect the current execution environment cleanly.

    Priority: explicit ``NEURAL_ODE_PLATFORM`` env var, then environment markers.
    Returns one of: ``"kaggle"``, ``"colab"``, ``"oci"``, ``"local"``.
    """
    explicit = os.environ.get("NEURAL_ODE_PLATFORM", "").strip().lower()
    if explicit in {"kaggle", "colab", "oci", "local"}:
        return explicit

    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"

    if (
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU") is not None
        or "COLAB_NOTEBOOK_ID" in os.environ
        or Path("/content").exists() and os.environ.get("HOSTNAME", "").startswith("")
        and "google.colab" in os.environ.get("JPY_PARENT_PID", "")
    ):
        return "colab"
    # More reliable Colab check via importable module
    try:
        import importlib.util

        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except Exception:
        pass

    if os.environ.get("OCI_REGION") or Path("/opt/neural_ode_symbolic").exists():
        return "oci"

    return "local"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class ProjectPaths:
    """Centralized, OS-agnostic paths for code, data, results, checkpoints, and logs."""

    platform: str
    repo_root: Path
    work_root: Path
    data_dir: Path
    results_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    figures_dir: Path
    bundles_dir: Path
    extra_data_dirs: list[Path] = field(default_factory=list)

    def ensure_dirs(self) -> "ProjectPaths":
        """Create writable output directories if missing."""
        for p in (
            self.data_dir,
            self.results_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.figures_dir,
            self.bundles_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return self

    # Chain-specific convenience paths (match existing repo layout by default)
    @property
    def real_results_dir(self) -> Path:
        return self.results_dir / "real" if (self.results_dir != self.repo_root / "real_data" / "results") else self.results_dir / "real"

    @property
    def real_data_dir(self) -> Path:
        if self.platform == "local":
            return self.repo_root / "real_data" / "data"
        return self.data_dir

    @property
    def synth_results_dir(self) -> Path:
        if self.platform == "local":
            return self.repo_root / "synthetic" / "results" / "synth"
        return self.results_dir / "synth"

    @property
    def toggle_results_dir(self) -> Path:
        if self.platform == "local":
            return self.repo_root / "project" / "results" / "phase1"
        return self.results_dir / "phase1"

    @property
    def sergio_dir(self) -> Path:
        return self.repo_root / "sergio_validation"

    @property
    def preregistration_file(self) -> Path:
        return self.repo_root / "PREREGISTRATION.json"

    @property
    def datasets_manifest(self) -> Path:
        return self.repo_root / "datasets.json"

    def to_dict(self) -> dict:
        return {
            "platform": self.platform,
            "repo_root": str(self.repo_root),
            "work_root": str(self.work_root),
            "data_dir": str(self.data_dir),
            "results_dir": str(self.results_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "logs_dir": str(self.logs_dir),
            "figures_dir": str(self.figures_dir),
            "bundles_dir": str(self.bundles_dir),
            "extra_data_dirs": [str(p) for p in self.extra_data_dirs],
        }


def get_paths(
    platform: Optional[str] = None,
    repo_root: Optional[Path | str] = None,
    work_root: Optional[Path | str] = None,
    create: bool = False,
) -> ProjectPaths:
    """Build portable ``ProjectPaths`` respecting env overrides and platform conventions."""
    plat = (platform or detect_platform()).lower()
    repo = Path(repo_root or os.environ.get("NEURAL_ODE_REPO_ROOT") or _default_repo_root()).resolve()

    env_work = os.environ.get("NEURAL_ODE_WORK_ROOT")
    if work_root is not None:
        work = Path(work_root).resolve()
    elif env_work:
        work = Path(env_work).resolve()
    elif plat == "kaggle":
        work = Path("/kaggle/working/neural_ode_outputs")
    elif plat == "colab":
        drive_root = Path("/content/drive/MyDrive/neural_ode_symbolic")
        work = drive_root if drive_root.parent.exists() else Path("/content/neural_ode_outputs")
    elif plat == "oci":
        work = Path(os.environ.get("OCI_WORK_ROOT", str(repo / "oci_workspace")))
    else:
        work = repo

    env_data = os.environ.get("NEURAL_ODE_DATA_DIR")
    if env_data:
        data_dir = Path(env_data).resolve()
    elif plat == "local":
        data_dir = repo / "real_data" / "data"
    else:
        data_dir = work / "data"

    extra_dirs: list[Path] = []
    if plat == "kaggle":
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            extra_dirs.append(kaggle_input)
            for child in sorted(kaggle_input.iterdir()):
                if child.is_dir():
                    extra_dirs.append(child)
    elif plat == "colab":
        drive_data = Path("/content/drive/MyDrive/neural_ode_symbolic/data")
        if drive_data.exists():
            extra_dirs.append(drive_data)
    # Always allow repo caches as fallback read location
    for fallback in (repo / "real_data" / "data", repo / "data"):
        if fallback.exists() and fallback != data_dir:
            extra_dirs.append(fallback)

    if plat == "local":
        results_dir = Path(os.environ.get("NEURAL_ODE_RESULTS_DIR", str(repo / "real_data" / "results")))
        figures_dir = Path(os.environ.get("NEURAL_ODE_FIGURES_DIR", str(repo / "figures_article")))
    else:
        results_dir = Path(os.environ.get("NEURAL_ODE_RESULTS_DIR", str(work / "results")))
        figures_dir = Path(os.environ.get("NEURAL_ODE_FIGURES_DIR", str(work / "figures_article")))

    checkpoints_dir = Path(os.environ.get("NEURAL_ODE_CHECKPOINTS_DIR", str(work / "checkpoints")))
    logs_dir = Path(os.environ.get("NEURAL_ODE_LOGS_DIR", str(work / "logs")))
    bundles_dir = Path(os.environ.get("NEURAL_ODE_BUNDLES_DIR", str(work / "bundles")))

    paths = ProjectPaths(
        platform=plat,
        repo_root=repo,
        work_root=work,
        data_dir=data_dir,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        figures_dir=figures_dir,
        bundles_dir=bundles_dir,
        extra_data_dirs=extra_dirs,
    )
    if create:
        paths.ensure_dirs()
    return paths
