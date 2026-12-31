"""Shared portable cloud infrastructure for Neural ODE + Symbolic Distillation.

Provides a single scientific runtime layer shared across Local (Windows/Linux/macOS),
Kaggle Notebooks, Google Colab, and Oracle Cloud Infrastructure (OCI).
"""

from .paths import ProjectPaths, detect_platform, get_paths
from .resources import (
    HardwareProfile,
    ResourcePlan,
    build_resource_plan,
    detect_hardware,
    resolve_device,
    configure_torch_threads,
)
from .checkpoints import (
    CheckpointManager,
    atomic_json_dump,
    atomic_npz_save,
    atomic_torch_save,
    is_job_complete,
    load_json_safe,
)
from .config import load_platform_config, merge_dicts, get_git_commit
from .logging_utils import ExperimentLogger, make_run_id
from .sync import (
    build_manifest,
    export_bundle,
    import_bundle,
    verify_manifest,
)
from .data_manager import resolve_dataset, download_with_verify, ensure_all_datasets

__all__ = [
    "ProjectPaths",
    "detect_platform",
    "get_paths",
    "HardwareProfile",
    "ResourcePlan",
    "build_resource_plan",
    "detect_hardware",
    "resolve_device",
    "configure_torch_threads",
    "CheckpointManager",
    "atomic_json_dump",
    "atomic_npz_save",
    "atomic_torch_save",
    "is_job_complete",
    "load_json_safe",
    "load_platform_config",
    "merge_dicts",
    "get_git_commit",
    "ExperimentLogger",
    "make_run_id",
    "build_manifest",
    "export_bundle",
    "import_bundle",
    "verify_manifest",
    "resolve_dataset",
    "download_with_verify",
    "ensure_all_datasets",
]
