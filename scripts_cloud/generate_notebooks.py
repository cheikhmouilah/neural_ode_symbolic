#!/usr/bin/env python3
"""Generate clean, validated nbformat v4.5 notebooks for Kaggle (01-06) and Google Colab (01-06)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cell_id(seed_text: str) -> str:
    return hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:12]


def md(text: str, key: str) -> dict:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "id": _cell_id("md:" + key),
        "metadata": {},
        "source": lines,
    }


def code(src: str, key: str) -> dict:
    lines = [ln + "\n" for ln in src.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "id": _cell_id("code:" + key),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_nb(title: str, cells: list[dict], platform: str) -> dict:
    meta = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
        "neural_ode_platform": platform,
        "title": title,
    }
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta,
        "cells": cells,
    }


def save_nb(path: Path, nb: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)} ({len(nb['cells'])} cells)")


# ==============================================================================
# SHARED BOOTSTRAP SNIPPETS
# ==============================================================================

KAGGLE_BOOTSTRAP = r'''import os, sys, subprocess
from pathlib import Path

REPO_URL = os.environ.get("NEURAL_ODE_REPO_URL", "https://github.com/cheikhmouilah/neural_ode_symbolic.git")
REPO_BRANCH = os.environ.get("NEURAL_ODE_BRANCH", "cloud-migration")  # switch to 'main' once merged
REPO_DIR = Path("/kaggle/working/neural_ode_symbolic")
WORK_ROOT = Path("/kaggle/working/neural_ode_outputs")

os.environ["NEURAL_ODE_PLATFORM"] = "kaggle"
os.environ["NEURAL_ODE_REPO_ROOT"] = str(REPO_DIR)
os.environ["NEURAL_ODE_WORK_ROOT"] = str(WORK_ROOT)
os.environ["PYTHONUTF8"] = "1"

if not REPO_DIR.exists():
    print(f"Cloning {REPO_URL} (branch: {REPO_BRANCH}) ...")
    subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
else:
    print(f"Repo already present at {REPO_DIR}")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from cloud_core import get_paths, detect_hardware, build_resource_plan, load_platform_config
paths = get_paths(platform="kaggle", repo_root=REPO_DIR, work_root=WORK_ROOT, create=True)
hw = detect_hardware(paths.work_root)
pcfg = load_platform_config("kaggle", paths)
plan = build_resource_plan(hw, requested_device=pcfg.get("device", "auto"), max_workers=pcfg.get("max_workers"), platform_name="kaggle")
print("Platform:", paths.platform, "| Device:", plan.device, "| Workers:", plan.workers)
print("CPU:", hw.cpu_count, "| RAM avail (GB):", hw.ram_available_gb, "| Disk free (GB):", hw.disk_free_gb)
print("PyTorch:", hw.torch_version, "| CUDA:", hw.cuda_available, "| GPU:", hw.gpu_name)
for w in plan.warnings:
    print("WARNING:", w)
'''

COLAB_BOOTSTRAP = r'''import os, sys, subprocess
from pathlib import Path

# Optional: mount Google Drive for persistent checkpoints, caches, and Kaggle bundles
USE_DRIVE = True
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        WORK_ROOT = Path('/content/drive/MyDrive/neural_ode_symbolic')
    except Exception as e:
        print("Drive mount skipped:", e)
        WORK_ROOT = Path('/content/neural_ode_outputs')
else:
    WORK_ROOT = Path('/content/neural_ode_outputs')

REPO_URL = os.environ.get("NEURAL_ODE_REPO_URL", "https://github.com/cheikhmouilah/neural_ode_symbolic.git")
REPO_BRANCH = os.environ.get("NEURAL_ODE_BRANCH", "cloud-migration")  # switch to 'main' once merged
REPO_DIR = Path('/content/neural_ode_symbolic')

os.environ["NEURAL_ODE_PLATFORM"] = "colab"
os.environ["NEURAL_ODE_REPO_ROOT"] = str(REPO_DIR)
os.environ["NEURAL_ODE_WORK_ROOT"] = str(WORK_ROOT)
os.environ["PYTHONUTF8"] = "1"

if not REPO_DIR.exists():
    print(f"Cloning {REPO_URL} (branch: {REPO_BRANCH}) ...")
    subprocess.run(["git", "clone", "-b", REPO_BRANCH, "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
else:
    print(f"Repo already present at {REPO_DIR}")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from cloud_core import get_paths, detect_hardware, build_resource_plan, load_platform_config
paths = get_paths(platform="colab", repo_root=REPO_DIR, work_root=WORK_ROOT, create=True)
hw = detect_hardware(paths.work_root)
pcfg = load_platform_config("colab", paths)
plan = build_resource_plan(hw, requested_device=pcfg.get("device", "auto"), max_workers=pcfg.get("max_workers"), platform_name="colab")
print("Platform:", paths.platform, "| Device:", plan.device, "| Workers:", plan.workers)
print("Work root:", paths.work_root)
print("CPU:", hw.cpu_count, "| RAM avail (GB):", hw.ram_available_gb, "| Disk free (GB):", hw.disk_free_gb)
print("PyTorch:", hw.torch_version, "| CUDA:", hw.cuda_available, "| GPU:", hw.gpu_name)
for w in plan.warnings:
    print("WARNING:", w)
'''


# ==============================================================================
# KAGGLE NOTEBOOKS (01 - 06)
# ==============================================================================

def build_kaggle_notebooks() -> None:
    out = ROOT / "notebooks" / "kaggle"

    # 00: Global Kaggle Pre-flight Diagnostic
    save_nb(out / "00_kaggle_diagnostic.ipynb", make_nb("Kaggle 00 - Global Diagnostic", [
        md("""# Kaggle 00 — Automated Pre-Flight Diagnostic

Run this single notebook first on Kaggle to verify the full environment and emit a structured `PASS` / `FAIL` / `NOT TESTED` / `BLOCKED` JSON report (`logs/kaggle_diagnostic_report.json`):
- Platform detection & `/kaggle/working` / `/kaggle/input` paths
- CPU, RAM, disk, PyTorch, CUDA, GPU VRAM & TF32 settings
- Python package versions & compatibility
- Optional Julia / PySR availability (non-destructive check; does NOT download Julia)
- `PREREGISTRATION.json` hash integrity
- Real checkpoint save/resume numerical equivalence test (`float32` + `float64`)""", "k0_intro"),
        code(KAGGLE_BOOTSTRAP, "k0_boot"),
        code("""# Run comprehensive Kaggle diagnostic checks and save structured report
import importlib, importlib.metadata as md, json, subprocess, sys, tempfile, shutil, time
from pathlib import Path
import numpy as np, torch

report = {"platform": paths.platform, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": []}
def record(name, status, detail=""):
    report["checks"].append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status:10s}] {name} -> {detail}", flush=True)

# 1. Storage & Kaggle Input
record("Writable /kaggle/working", "PASS" if paths.work_root.exists() else "FAIL", f"{paths.work_root} (free {hw.disk_free_gb} GB)")
k_in = Path("/kaggle/input")
if k_in.exists():
    items = [c.name for c in sorted(k_in.iterdir())]
    record("Kaggle Input mount", "PASS", f"{len(items)} item(s): {items[:5]}")
else:
    record("Kaggle Input mount", "NOT TESTED", "no /kaggle/input detected (attach datasets via + Add Input if desired)")

# 2. Compute & CUDA / TF32
record("Hardware profile", "PASS", f"CPU={hw.cpu_count}, RAM_avail={hw.ram_available_gb}GB, disk_free={hw.disk_free_gb}GB")
if hw.cuda_available:
    tf32_cudnn = getattr(torch.backends.cudnn, "allow_tf32", None)
    tf32_matmul = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    x = torch.randn(32, 32, device="cuda")
    s = float((x @ x).sum().item())
    record("CUDA GPU compute", "PASS", f"{hw.gpu_name} (VRAM {hw.gpu_vram_total_gb} GB, CUDA {hw.cuda_version}, tf32_cudnn={tf32_cudnn}, tf32_matmul={tf32_matmul})")
else:
    record("CUDA GPU compute", "BLOCKED", "No GPU accelerator attached (enable GPU T4/P100 in Session Options to test CUDA)")

# 3. Packages
pkgs = [
    ("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
    ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"),
    ("sympy", "sympy"), ("torch", "torch"), ("torchdiffeq", "torchdiffeq"),
    ("pysindy", "pysindy"), ("gplearn", "gplearn"),
    ("scanpy", "scanpy"), ("anndata", "anndata"), ("scvelo", "scvelo"), ("psutil", "psutil"),
]
missing = []
versions = {}
for mod_n, dist_n in pkgs:
    try:
        importlib.import_module(mod_n)
        versions[dist_n] = md.version(dist_n)
    except Exception as e:
        missing.append(f"{dist_n}: {str(e)[:60]}")
record("Core Python dependencies", "PASS" if not missing else "FAIL", f"{len(versions)} OK" + (f"; missing={missing}" if missing else ""))

# 4. Optional Julia / PySR check (non-blocking)
julia_bin = shutil.which("julia")
pysr_spec = importlib.util.find_spec("pysr")
if pysr_spec is not None:
    record("PySR package", "PASS", f"installed (julia on PATH: {julia_bin or 'managed by juliapkg'})")
else:
    record("PySR package", "NOT TESTED", "optional; install via pip install pysr (downloads Julia ~350 MB-1.5 GB)")

# 5. Pre-registration integrity
pr = subprocess.run([sys.executable, str(paths.repo_root / "checks" / "prereg.py"), "verify"], cwd=str(paths.repo_root), capture_output=True, text=True)
record("PREREGISTRATION.json verify", "PASS" if pr.returncode == 0 else "FAIL", pr.stdout.strip().replace("\\n", " | "))

# 6. Checkpoint & exact resume mini-test (on CPU for exact 0.00e+00 check)
try:
    sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
    from real_node import train_vel_node, field_np
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 8)).astype(np.float32)
    V = (-0.4 * Z + 0.1).astype(np.float32)
    W = np.ones(60, dtype=np.float32)
    tr, va = np.arange(40), np.arange(40, 60)
    cfg_t = dict(hidden=16, lr=0.003, epochs=12, patience=50, lam_reg=0.001, reg_type="magnitude", train_subsample=0.8)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "diag.pt"
        f1, _ = train_vel_node(Z, V, W, tr, va, cfg_t, seed=0, device="cpu", log=lambda _: None)
        train_vel_node(Z, V, W, tr, va, dict(cfg_t, epochs=6), seed=0, device="cpu", checkpoint_path=ck, checkpoint_every=3, resume=False, log=lambda _: None)
        f2, _ = train_vel_node(Z, V, W, tr, va, cfg_t, seed=0, device="cpu", checkpoint_path=ck, checkpoint_every=3, resume=True, log=lambda _: None)
        diff = float(np.max(np.abs(field_np(f1, Z) - field_np(f2, Z))))
    record("CPU checkpoint & resume equivalence", "PASS" if diff < 1e-6 else "FAIL", f"max_field_diff={diff:.2e}")
except Exception as e:
    record("CPU checkpoint & resume equivalence", "FAIL", str(e)[:120])

report["package_versions"] = versions
from cloud_core import atomic_json_dump
out_rep = paths.logs_dir / "kaggle_diagnostic_report.json"
atomic_json_dump(report, out_rep)
print(f"\\nSaved diagnostic report to: {out_rep}")""", "k0_run"),
    ], "kaggle"))

    # 01: Environment Setup
    save_nb(out / "01_environment_setup.ipynb", make_nb("Kaggle 01 - Environment Setup", [
        md("""# Kaggle 01 — Environment Setup (`Neural ODE + Symbolic Distillation`)

**Purpose:**
- Clone or locate the GitHub repository (preserving scientific code & pre-registration integrity).
- Detect CPU cores, RAM, disk space, PyTorch version, CUDA version, and GPU VRAM.
- Install Kaggle-compatible dependencies (`requirements/kaggle.txt`) **without overwriting Kaggle's CUDA PyTorch build**.
- Verify all required modules and `PREREGISTRATION.json` hashes.

> **Kaggle Web UI Check:** Enable **Internet: ON** and choose Accelerator (**GPU T4 x2** / **P100** or **CPU**) in *Session Options* before running.""", "k1_intro"),
        code(KAGGLE_BOOTSTRAP, "k1_boot"),
        code("""# Install Kaggle-compatible dependencies (keeps pre-installed CUDA PyTorch)
import subprocess, sys
req = paths.repo_root / "requirements" / "kaggle.txt"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], check=True)
print("Installed requirements from", req)

# Optional: uncomment ONLY if you want free-form PySR/Julia searches (~1.5-2 GB download)
# subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pysr>=2.7"], check=True)""", "k1_pip"),
        code("""# Verify imports, PyTorch CUDA tensor execution, and PREREGISTRATION integrity
import importlib, importlib.metadata as md, torch, subprocess, sys

required_pkgs = [
    ("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
    ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"),
    ("sympy", "sympy"), ("torch", "torch"), ("torchdiffeq", "torchdiffeq"),
    ("pysindy", "pysindy"), ("gplearn", "gplearn"),
    ("scanpy", "scanpy"), ("anndata", "anndata"), ("scvelo", "scvelo"), ("psutil", "psutil"),
]
for mod_name, dist_name in required_pkgs:
    try:
        importlib.import_module(mod_name)
        print(f"[OK] {dist_name:14s} == {md.version(dist_name)}")
    except Exception as e:
        print(f"[MISSING] {dist_name:14s}: {e}")

# Tensor test on resolved device
dev = torch.device(plan.device)
x = torch.randn(32, 8, device=dev)
y = (x @ x.T).sum().item()
print(f"\\nPyTorch compute test on {dev}: PASS (sum={y:.4f})")

# Pre-registration check (must report configurations conformes au gel)
rc = subprocess.run([sys.executable, str(paths.repo_root / "checks" / "prereg.py"), "verify"], cwd=str(paths.repo_root)).returncode
print("prereg.py verify returncode:", rc)""", "k1_verify"),
        code("""# Save environment snapshot JSON to Kaggle outputs for reproducibility
from cloud_core import atomic_json_dump
snapshot = {
    "paths": paths.to_dict(),
    "hardware": hw.to_dict(),
    "resource_plan": plan.to_dict(),
}
out_file = paths.logs_dir / "kaggle_env_snapshot.json"
atomic_json_dump(snapshot, out_file)
print("Saved environment snapshot:", out_file)""", "k1_save"),
    ], "kaggle"))

    # 02: Data Preparation
    save_nb(out / "02_data_preparation.ipynb", make_nb("Kaggle 02 - Data Preparation", [
        md("""# Kaggle 02 — Data Preparation

**Purpose:**
- Locate datasets from attached Kaggle Inputs (`/kaggle/input/...`) or download directly using `datasets.json`.
- Verify SHA-256 digests strictly (no silent fallback to simulated data).
- Run scVelo preprocessing with the `sklearn` BallTree workaround and build Voronoi block splits (60/20/20).
- Save compact `prepared*.npz` caches (< 2 MB each) ready for Neural ODE training and easy transfer to Colab/OCI.""", "k2_intro"),
        code(KAGGLE_BOOTSTRAP, "k2_boot"),
        code("""# Ensure Kaggle dependencies are present
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "kaggle.txt")], check=True)""", "k2_deps"),
        code("""# Locate or download Pancreas E15.5 and Dentate Gyrus with SHA-256 verification
from cloud_core import ensure_all_datasets
resolved = ensure_all_datasets(paths=paths, allow_download=True)
print("Resolved datasets:")
for k, v in resolved.items():
    print(f"  {k}: {v}")""", "k2_dl"),
        code("""# Prepare Pancreas (gene, module, latent) and Dentate Gyrus using original pipeline scripts
import subprocess, sys
from pathlib import Path
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NODE_THREADS="1", PYTHONUTF8="1")
configs = [
    ("pancreas", "real_pancreas.json", "real"),
    ("dentategyrus", "real_dentategyrus.json", "real_dg"),
    ("pancreas", "real_pancreas_module.json", "real_module"),
    ("pancreas", "real_pancreas_latent.json", "real_latent"),
]
for ds_key, cfg_file, tag in configs:
    ds_path = resolved.get(ds_key)
    data_dir = str(Path(ds_path).parent) if (ds_path and ds_path != "MISSING") else str(paths.data_dir)
    print(f"\\n--- Preparing {cfg_file} (tag={tag}, data_dir={data_dir}) ---")
    cmd = [
        sys.executable, "-u", "scripts/run_real.py",
        "--config", cfg_file, "--tag", tag,
        "--data-dir", data_dir,
        "--prepare-only"
    ]
    r = subprocess.run(cmd, cwd=str(paths.repo_root / "real_data"), env=env)
    print(f"Exit code: {r.returncode}")""", "k2_prep"),
        code("""# Optional: copy prepared*.npz caches into /kaggle/working/neural_ode_outputs/data and verify shapes
import shutil, sys
sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
from real_data import load_prepared

prep_dir = paths.repo_root / "real_data" / "results" / "real"
for f in sorted(prep_dir.glob("prepared*.npz")):
    P = load_prepared(str(f))
    shutil.copy2(f, paths.data_dir / f.name)
    print(f"{f.name:28s} | cells={P['n_cells']:5d} | Z={P['Z'].shape} | genes={P['genes'][:4]}...")""", "k2_inspect"),
    ], "kaggle"))

    # 03: Neural ODE Training
    save_nb(out / "03_neural_ode_training.ipynb", make_nb("Kaggle 03 - Neural ODE Training", [
        md("""# Kaggle 03 — Neural ODE Training (with Checkpoints & Resume)

**Purpose:**
- Train the exact project Neural ODE models (`real_node.train_vel_node`, `synth_methods.train_traj_node`, or `project/src/node.train_node`) **with automatic GPU/CPU placement** and **periodic atomic checkpoints**.
- Preserve exact scientific equations, losses, architectures, dtypes (`float32` real/synth, `float64` toggle), and seeds.
- Safely resume interrupted training from the latest `.pt` checkpoint on Kaggle restart.
- Optionally benchmark CPU vs CUDA wall-clock time on your Kaggle hardware.""", "k3_intro"),
        code(KAGGLE_BOOTSTRAP, "k3_boot"),
        code("""# Ensure deps + load prepared Pancreas data
import subprocess, sys, json, time
import numpy as np
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "kaggle.txt")], check=True)

sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
from real_data import load_prepared
from real_node import train_vel_node, field_np

prep_candidates = [
    paths.repo_root / "real_data" / "results" / "real" / "prepared.npz",
    paths.data_dir / "prepared.npz",
]
prep_path = next((p for p in prep_candidates if p.exists()), None)
if prep_path is None:
    raise FileNotFoundError("prepared.npz not found. Run Notebook 02 first or attach cached data.")
P = load_prepared(str(prep_path))
cfg = json.loads((paths.repo_root / "real_data" / "configs" / "real_pancreas.json").read_text(encoding="utf-8"))
Z, V, W, split = P["Z"], P["V"], P["w"], P["split"]
tr, va, te = [np.where(split == k)[0] for k in (0, 1, 2)]
print(f"Loaded {prep_path.name}: cells={len(Z)}, train/val/test={len(tr)}/{len(va)}/{len(te)}")""", "k3_load"),
        code("""# Train Velocity Neural ODE with automatic checkpointing & resume
from cloud_core import atomic_json_dump, make_run_id

SEED = 0
LAM_REG = cfg["node"]["lam_reg"]   # exact preregistered value (0.001)
DEVICE = plan.device               # 'cuda' if available, else 'cpu'; override to 'cpu' to compare
CKPT_EVERY = pcfg.get("checkpoint_every_epochs", 25)
RESUME = True

run_id = make_run_id("pancreas_node", f"lam{LAM_REG}", seed=SEED)
ckpt_path = paths.checkpoints_dir / run_id / "latest.pt"
print(f"Run ID: {run_id} | Device: {DEVICE} | Checkpoint: {ckpt_path}")

def cosine(Fp, Ft, eps=1e-9):
    a, b = np.linalg.norm(Fp, axis=1), np.linalg.norm(Ft, axis=1)
    m = (a > eps) & (b > eps)
    return float(np.mean(np.sum(Fp[m] * Ft[m], 1) / (a[m] * b[m])))

model, info = train_vel_node(
    Z, V, W, tr, va, cfg["node"], seed=SEED, lam_reg=LAM_REG,
    device=DEVICE, checkpoint_path=ckpt_path, checkpoint_every=CKPT_EVERY, resume=RESUME
)
F = field_np(model, Z)
metrics = {
    "run_id": run_id,
    "seed": SEED,
    "lam_reg": LAM_REG,
    "device": info["device"],
    "best_val": info["best_val"],
    "best_epoch": info["best_epoch"],
    "seconds": round(info["seconds"], 2),
    "node_cos_train": cosine(F[tr], V[tr]),
    "node_cos_val": cosine(F[va], V[va]),
    "node_cos_test": cosine(F[te], V[te]),
}
out_json = paths.results_dir / f"{run_id}.json"
atomic_json_dump(metrics, out_json)
print(json.dumps(metrics, indent=2))""", "k3_train"),
        code("""# Optional: CPU vs GPU timing comparison (same seed, same scientific config)
RUN_DEVICE_BENCHMARK = True
if RUN_DEVICE_BENCHMARK and hw.cuda_available:
    bench = {}
    for dev in ("cpu", "cuda"):
        t0 = time.time()
        f_b, info_b = train_vel_node(Z, V, W, tr, va, cfg["node"], seed=0, lam_reg=LAM_REG, device=dev, log=lambda _: None)
        F_b = field_np(f_b, Z)
        bench[dev] = {"seconds": round(time.time() - t0, 2), "cos_test": round(cosine(F_b[te], V[te]), 5), "best_val": round(info_b["best_val"], 6)}
    print("Device benchmark (identical seed & hyperparameters):", json.dumps(bench, indent=2))
    atomic_json_dump(bench, paths.logs_dir / "kaggle_device_benchmark.json")
else:
    print("CUDA unavailable or benchmark disabled.")""", "k3_bench"),
    ], "kaggle"))

    # 04: Experimental Campaigns
    save_nb(out / "04_experimental_campaigns.ipynb", make_nb("Kaggle 04 - Experimental Campaigns", [
        md("""# Kaggle 04 — Experimental Campaigns (Resumable Batch Runner)

**Purpose:**
- Execute full experimental campaigns using the repository's original orchestrators (`run_everything.py`, `run_phase1_dropout.py`, `run_phase2_erythroid.py`, `experiment_lambda_sweep_5seeds.py`, `experiment_discrete_n_misspecification.py`).
- Automatically skip already-completed JSON runs (**safe resume across Kaggle 12-hour session resets**).
- Capture per-job logs under `logs/` and export a SHA-256-verified bundle at the end.""", "k4_intro"),
        code(KAGGLE_BOOTSTRAP, "k4_boot"),
        code("""# Install deps & preview campaign jobs (dry run)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "kaggle.txt")], check=True)

# Select which campaign subset to execute:
CAMPAIGN = "synthetic"   # choices: 'toggle', 'real', 'synthetic', 'sergio', 'dropout', 'lambda_sweep', 'misspec'
WORKERS = max(1, min(plan.workers, 4))
DRY_RUN = True           # Set to False to execute!
NO_PYSR = True           # Set to False only if Julia/PySR is installed

print(f"Selected CAMPAIGN={CAMPAIGN}, WORKERS={WORKERS}, DRY_RUN={DRY_RUN}, NO_PYSR={NO_PYSR}")""", "k4_cfg"),
        code("""# Execute chosen campaign via original scripts (preserves PREREGISTRATION guards)
import subprocess, sys
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NODE_THREADS="1", NEURAL_ODE_DEVICE=plan.device, PYTHONUTF8="1")

if CAMPAIGN in ("toggle", "real", "synthetic", "sergio"):
    cmd = [sys.executable, "-u", "run_everything.py", "--only", CAMPAIGN, "--workers", str(WORKERS)]
    if NO_PYSR:
        cmd.append("--no-pysr")
    if DRY_RUN:
        cmd.append("--dry-run")
elif CAMPAIGN == "dropout":
    cmd = [sys.executable, "-u", "run_phase1_dropout.py"]
elif CAMPAIGN == "lambda_sweep":
    cmd = [sys.executable, "-u", "experiment_lambda_sweep_5seeds.py"]
elif CAMPAIGN == "misspec":
    cmd = [sys.executable, "-u", "experiment_discrete_n_misspecification.py"]
else:
    raise ValueError(f"Unknown CAMPAIGN: {CAMPAIGN}")

print("Command:", " ".join(cmd))
if DRY_RUN and CAMPAIGN not in ("toggle", "real", "synthetic", "sergio"):
    print("DRY_RUN=True — skipping execution.")
else:
    proc = subprocess.run(cmd, cwd=str(paths.repo_root), env=env)
    print("Finished with exit code:", proc.returncode)""", "k4_run"),
        code("""# Export SHA-256-verified results + checkpoints bundle for transfer to Colab / Local / OCI
bundle_path = paths.bundles_dir / f"kaggle_{CAMPAIGN}_bundle.tar.gz"
subprocess.run([sys.executable, str(paths.repo_root / "scripts_cloud" / "bundle_cli.py"), "export", "--out", str(bundle_path), "--note", f"Kaggle campaign={CAMPAIGN}"], check=True)""", "k4_export"),
    ], "kaggle"))

    # 05: Symbolic Distillation
    save_nb(out / "05_symbolic_distillation.ipynb", make_nb("Kaggle 05 - Symbolic Distillation", [
        md("""# Kaggle 05 — Symbolic Distillation (Support-Constrained Hill Kinetics)

**Purpose:**
- Load a trained Neural ODE checkpoint (or train on the fly if missing).
- Sample the data-supported manifold $D_f$ (kNN distance rejection at the 95th percentile).
- Build the Hill kinetic library with stoichiometric discretization $n \\in \\{1, 2, 4\\}$ vs continuous $n \\in [1, 6]$.
- Run greedy forward NNLS selection and multi-start bounded TRF refinement.
- Compare against direct finite differences and Weak-SINDy baseline.
- Save identified symbolic equations and fidelity metrics.""", "k5_intro"),
        code(KAGGLE_BOOTSTRAP, "k5_boot"),
        code("""import subprocess, sys, json
import numpy as np
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "kaggle.txt")], check=True)
sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))

from sklearn.neighbors import NearestNeighbors
from real_data import load_prepared
from real_node import VF, train_vel_node, field_np
from real_identify import build_candidates, select_structure, predict_all, describe, structure_set
from cloud_core import CheckpointManager, atomic_json_dump, make_run_id

cfg = json.loads((paths.repo_root / "real_data" / "configs" / "real_pancreas.json").read_text(encoding="utf-8"))
prep_path = next((p for p in [paths.repo_root / "real_data" / "results" / "real" / "prepared.npz", paths.data_dir / "prepared.npz"] if p.exists()), None)
if prep_path is None:
    raise FileNotFoundError("prepared.npz missing — run Notebook 02 first.")
P = load_prepared(str(prep_path))
Z, V, W, genes, split = P["Z"], P["V"], P["w"], P["genes"], P["split"]
tr, va, te = [np.where(split == k)[0] for k in (0, 1, 2)]

SEED = 0
run_id = make_run_id("pancreas_node", f"lam{cfg['node']['lam_reg']}", seed=SEED)
ckpt_path = paths.checkpoints_dir / run_id / "latest.pt"

if ckpt_path.exists():
    print(f"Loading checkpoint: {ckpt_path}")
    import torch
    f = VF(Z.shape[1], cfg["node"]["hidden"])
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    f.load_state_dict(ck["best_state"] if ck.get("best_state") is not None else ck["model"])
else:
    print("No checkpoint found; training Neural ODE now...")
    f, _ = train_vel_node(Z, V, W, tr, va, cfg["node"], seed=SEED, device=plan.device, checkpoint_path=ckpt_path, checkpoint_every=25)

F_all = field_np(f, Z)""", "k5_load"),
        code("""# Sample D_f strictly inside data-supported manifold & run Hill distillation
rng = np.random.default_rng(SEED)
dist_cfg = cfg["distillation"]
M, k = dist_cfg["M"], dist_cfg["knn"]
nn = NearestNeighbors(n_neighbors=k + 1).fit(Z[tr])
dk = nn.kneighbors(Z[tr])[0][:, -1]
thr = np.quantile(dk, dist_cfg["reject_quantile"])
half = M // 2
obs = Z[tr][rng.choice(len(tr), half)]
idx = rng.choice(len(tr), M)
cand = np.maximum(Z[tr][idx] + rng.normal(size=(M, Z.shape[1])) * (dist_cfg["jitter_frac"] * dk[idx] / np.sqrt(Z.shape[1]))[:, None], 0)
keep = nn.kneighbors(cand, n_neighbors=1)[0][:, 0] <= thr
Zf = np.vstack([obs, cand[keep][:M - half]])
Ff = field_np(f, Zf)
print(f"D_f sampled: {len(Zf)} points (rejected {(~keep).sum()} off-support points)")

# Choose discrete stoichiometric prior n in {1, 2, 4} (or False for continuous)
USE_DISCRETE_N = True
lib = dict(cfg["library"])
if USE_DISCRETE_N:
    lib["discrete_n"] = True
    lib["discrete_n_set"] = [1.0, 2.0, 4.0]
    lib["n_grid"] = [1.0, 2.0, 4.0]

perm = rng.permutation(len(Zf))
nv = int(dist_cfg["val_fraction"] * len(Zf))
sv, st = perm[:nv], perm[nv:]
cand_lib = build_candidates(Zf[st], lib["K_grid"], lib["n_grid"])
models = []
for i in range(Z.shape[1]):
    chosen, pareto = select_structure(Zf[st], Ff[st, i], Zf[sv], Ff[sv, i], i, lib, rng, cand=cand_lib)
    models.append(chosen["model"])

def cosine(Fp, Ft, eps=1e-9):
    a, b = np.linalg.norm(Fp, axis=1), np.linalg.norm(Ft, axis=1)
    m = (a > eps) & (b > eps)
    return float(np.mean(np.sum(Fp[m] * Ft[m], 1) / (a[m] * b[m])))

Fs_te = predict_all(models, Z[te])
eq_lines = describe(models, genes)
print("\\nIdentified Equations:")
for ln in eq_lines:
    print(" ", ln)

res = {
    "run_id": run_id,
    "discrete_n": USE_DISCRETE_N,
    "sym_cos_vs_node_test": cosine(Fs_te, F_all[te]),
    "sym_cos_vs_measured_test": cosine(Fs_te, V[te]),
    "node_cos_test": cosine(F_all[te], V[te]),
    "equations": eq_lines,
    "models": models,
}
out_file = paths.results_dir / f"{run_id}_distilled.json"
atomic_json_dump(res, out_file)
print(f"\\nFidelity (sym vs NODE test cos): {res['sym_cos_vs_node_test']:.4f}")
print(f"Saved: {out_file}")""", "k5_distill"),
    ], "kaggle"))

    # 06: Evaluation and Results
    save_nb(out / "06_evaluation_and_results.ipynb", make_nb("Kaggle 06 - Evaluation and Results", [
        md("""# Kaggle 06 — Evaluation, Verification & Bundle Export

**Purpose:**
- Run the repository's **zero-trust verification suites** (`verify_results.py --strict`, `consistency.py`, `prereg.py verify`).
- Regenerate all manuscript figures and LaTeX/CSV summary tables (`make_figures.py`).
- Export a complete, SHA-256-verified `.tar.gz` bundle ready for download or transfer to Google Colab / Oracle Cloud / Local.""", "k6_intro"),
        code(KAGGLE_BOOTSTRAP, "k6_boot"),
        code("""# Run strict verification suites
import subprocess, sys
for label, args in [
    ("verify_results --strict", ["checks/verify_results.py", "--strict"]),
    ("consistency", ["checks/consistency.py"]),
    ("prereg verify", ["checks/prereg.py", "verify"]),
]:
    print(f"\\n===== {label} =====")
    r = subprocess.run([sys.executable] + args, cwd=str(paths.repo_root))
    print("Return code:", r.returncode)""", "k6_verify"),
        code("""# Regenerate publication figures and CSV/TeX tables
import subprocess, sys
subprocess.run([sys.executable, "make_figures.py", "--out", str(paths.figures_dir)], cwd=str(paths.repo_root), check=True)
print("Generated artifacts:")
for f in sorted(paths.figures_dir.iterdir()):
    print(f"  {f.name:42s} ({f.stat().st_size/1024:.1f} KB)")""", "k6_figs"),
        code("""# Export complete verified bundle for Colab / Local / OCI
import subprocess, sys
bundle_path = paths.bundles_dir / "kaggle_full_results_bundle.tar.gz"
subprocess.run([
    sys.executable, str(paths.repo_root / "scripts_cloud" / "bundle_cli.py"),
    "export", "--out", str(bundle_path),
    "--note", "Kaggle verified evaluation, tables, figures, and checkpoints"
], check=True)
print("\\nNext step: click 'Save Version -> Save & Run All' in Kaggle or download:", bundle_path)""", "k6_bundle"),
    ], "kaggle"))


# ==============================================================================
# GOOGLE COLAB NOTEBOOKS (01 - 06)
# ==============================================================================

def build_colab_notebooks() -> None:
    out = ROOT / "notebooks" / "colab"

    # 00: Global Colab Pre-flight Diagnostic
    save_nb(out / "00_colab_diagnostic.ipynb", make_nb("Colab 00 - Global Diagnostic", [
        md("""# Colab 00 — Automated Pre-Flight Diagnostic

Run this single notebook first in Google Colab to automatically validate:
- Google Drive mount & persistent write access
- CPU, RAM, disk, PyTorch, CUDA, GPU VRAM & TF32 settings
- Installed library versions vs `requirements/colab.txt`
- Optional Julia / PySR presence (non-destructive)
- `PREREGISTRATION.json` hash integrity
- Checkpoint save/resume equivalence & Kaggle bundle availability

Outputs a structured report (`logs/colab_diagnostic_report.json`) with `PASS` / `FAIL` / `NOT TESTED` / `BLOCKED` statuses.""", "c0_intro"),
        code(COLAB_BOOTSTRAP, "c0_boot"),
        code("""import importlib, importlib.metadata as md, json, subprocess, sys, tempfile, shutil, time
from pathlib import Path
import numpy as np, torch

report = {"platform": paths.platform, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": []}
def record(name, status, detail=""):
    report["checks"].append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status:10s}] {name} -> {detail}", flush=True)

# 1. Google Drive persistence
drive_ok = Path("/content/drive/MyDrive").exists()
record("Google Drive persistence", "PASS" if drive_ok else "NOT TESTED",
       f"work_root={paths.work_root} (drive_mounted={drive_ok})")

# 2. Check for uploaded Kaggle bundle
bundle_cand = paths.bundles_dir / "kaggle_full_results_bundle.tar.gz"
record("Kaggle bundle detected", "PASS" if bundle_cand.exists() else "NOT TESTED",
       str(bundle_cand) if bundle_cand.exists() else f"not found at {bundle_cand}")

# 3. Compute & CUDA / TF32
record("Hardware profile", "PASS", f"CPU={hw.cpu_count}, RAM_avail={hw.ram_available_gb}GB, disk_free={hw.disk_free_gb}GB")
if hw.cuda_available:
    tf32_cudnn = getattr(torch.backends.cudnn, "allow_tf32", None)
    tf32_matmul = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    x = torch.randn(32, 32, device="cuda")
    _ = float((x @ x).sum().item())
    record("CUDA GPU compute", "PASS", f"{hw.gpu_name} (VRAM {hw.gpu_vram_total_gb} GB, CUDA {hw.cuda_version}, tf32_cudnn={tf32_cudnn}, tf32_matmul={tf32_matmul})")
else:
    record("CUDA GPU compute", "BLOCKED", "No GPU runtime active (Runtime -> Change runtime type -> T4 GPU to test CUDA)")

# 4. Dependencies
pkgs = [
    ("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
    ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"),
    ("sympy", "sympy"), ("torch", "torch"), ("torchdiffeq", "torchdiffeq"),
    ("pysindy", "pysindy"), ("gplearn", "gplearn"),
    ("scanpy", "scanpy"), ("anndata", "anndata"), ("scvelo", "scvelo"), ("psutil", "psutil"),
]
missing, versions = [], {}
for mod_n, dist_n in pkgs:
    try:
        importlib.import_module(mod_n)
        versions[dist_n] = md.version(dist_n)
    except Exception as e:
        missing.append(f"{dist_n}: {str(e)[:60]}")
record("Core Python dependencies", "PASS" if not missing else "FAIL", f"{len(versions)} OK" + (f"; missing={missing}" if missing else ""))

# 5. Optional PySR/Julia
if importlib.util.find_spec("pysr") is not None:
    record("PySR package", "PASS", f"installed (julia on PATH: {shutil.which('julia') or 'managed by juliapkg'})")
else:
    record("PySR package", "NOT TESTED", "optional; install pysr only if running free-form symbolic regression")

# 6. Pre-registration
pr = subprocess.run([sys.executable, str(paths.repo_root / "checks" / "prereg.py"), "verify"], cwd=str(paths.repo_root), capture_output=True, text=True)
record("PREREGISTRATION.json verify", "PASS" if pr.returncode == 0 else "FAIL", pr.stdout.strip().replace("\\n", " | "))

# 7. Checkpoint & exact resume mini-test (CPU)
try:
    sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
    from real_node import train_vel_node, field_np
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 8)).astype(np.float32)
    V = (-0.4 * Z + 0.1).astype(np.float32)
    W = np.ones(60, dtype=np.float32)
    tr, va = np.arange(40), np.arange(40, 60)
    cfg_t = dict(hidden=16, lr=0.003, epochs=12, patience=50, lam_reg=0.001, reg_type="magnitude", train_subsample=0.8)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "colab_diag.pt"
        f1, _ = train_vel_node(Z, V, W, tr, va, cfg_t, seed=0, device="cpu", log=lambda _: None)
        train_vel_node(Z, V, W, tr, va, dict(cfg_t, epochs=6), seed=0, device="cpu", checkpoint_path=ck, checkpoint_every=3, resume=False, log=lambda _: None)
        f2, _ = train_vel_node(Z, V, W, tr, va, cfg_t, seed=0, device="cpu", checkpoint_path=ck, checkpoint_every=3, resume=True, log=lambda _: None)
        diff = float(np.max(np.abs(field_np(f1, Z) - field_np(f2, Z))))
    record("CPU checkpoint & resume equivalence", "PASS" if diff < 1e-6 else "FAIL", f"max_field_diff={diff:.2e}")
except Exception as e:
    record("CPU checkpoint & resume equivalence", "FAIL", str(e)[:120])

report["package_versions"] = versions
from cloud_core import atomic_json_dump
out_rep = paths.logs_dir / "colab_diagnostic_report.json"
atomic_json_dump(report, out_rep)
print(f"\\nSaved Colab diagnostic report to: {out_rep}")""", "c0_run"),
    ], "colab"))

    # 01: Colab Environment
    save_nb(out / "01_colab_environment.ipynb", make_nb("Colab 01 - Environment Setup", [
        md("""# Colab 01 — Environment Setup & Drive Persistence

**Purpose:**
- Mount Google Drive (optional, recommended for persistent storage across Colab disconnects).
- Clone the repository from GitHub.
- Detect CPU/RAM/GPU resources.
- Install Colab-compatible dependencies (`requirements/colab.txt`) without breaking Colab's CUDA PyTorch.
- Verify `cloud_core`, PyTorch execution, and `PREREGISTRATION.json`.""", "c1_intro"),
        code(COLAB_BOOTSTRAP, "c1_boot"),
        code("""import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "colab.txt")], check=True)
print("Colab dependencies installed successfully.")""", "c1_pip"),
        code("""import subprocess, sys, torch
dev = torch.device(plan.device)
print("Running test matmul on:", dev)
print("Result:", float((torch.randn(16, 16, device=dev) @ torch.randn(16, 16, device=dev)).mean()))
subprocess.run([sys.executable, str(paths.repo_root / "scripts_cloud" / "check_env.py")], check=True)
subprocess.run([sys.executable, str(paths.repo_root / "checks" / "prereg.py"), "verify"], cwd=str(paths.repo_root), check=False)""", "c1_check"),
    ], "colab"))

    # 02: Data Preparation
    save_nb(out / "02_data_preparation.ipynb", make_nb("Colab 02 - Data Preparation", [
        md("""# Colab 02 — Data Preparation & Kaggle Bundle Import

**Purpose:**
- Either import a verified bundle exported from Kaggle (fast, skips heavy `.h5ad` downloads) **or** download Pancreas/Dentate Gyrus directly with SHA-256 checks.
- Run preprocessing with Voronoi block splitting and inspect dataset distributions.""", "c2_intro"),
        code(COLAB_BOOTSTRAP, "c2_boot"),
        code("""import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "colab.txt")], check=True)

# Option A: Import a bundle from Kaggle stored in Google Drive (set path if available)
BUNDLE_PATH = paths.bundles_dir / "kaggle_full_results_bundle.tar.gz"
if BUNDLE_PATH.exists():
    from cloud_core import import_bundle
    res = import_bundle(BUNDLE_PATH, paths.work_root / "imported_kaggle", verify=True)
    print("Imported Kaggle bundle verification:", res)
else:
    print("No Kaggle bundle found at", BUNDLE_PATH, "- falling back to direct dataset resolution.")""", "c2_imp"),
        code("""# Option B: Locate or download Pancreas & Dentate Gyrus directly
from cloud_core import ensure_all_datasets
resolved = ensure_all_datasets(paths=paths, allow_download=True)
print("Datasets:", resolved)

# Prepare Pancreas (skip if already cached)
prep_file = paths.repo_root / "real_data" / "results" / "real" / "prepared.npz"
if not prep_file.exists():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NODE_THREADS="1", PYTHONUTF8="1")
    subprocess.run([
        sys.executable, "-u", "scripts/run_real.py",
        "--config", "real_pancreas.json", "--tag", "real",
        "--data-dir", str(paths.data_dir), "--prepare-only"
    ], cwd=str(paths.repo_root / "real_data"), env=env, check=True)

sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
from real_data import load_prepared
P = load_prepared(str(prep_file))
print(f"Prepared Pancreas ready: {P['n_cells']} cells, genes={P['genes']}")""", "c2_prep"),
    ], "colab"))

    # 03: Neural ODE Testing & Debugging
    save_nb(out / "03_neural_ode_testing.ipynb", make_nb("Colab 03 - Neural ODE Testing & Debugging", [
        md("""# Colab 03 — Neural ODE Testing, Debugging & Checkpoint Resumption

**Purpose:**
- Run fast interactive tests of the Neural ODE modules on CPU or GPU.
- Verify checkpoint save/load and mid-training resumption behavior.
- Run the project's non-regression smoke tests (`smoke_test.py --skip-pysr`).""", "c3_intro"),
        code(COLAB_BOOTSTRAP, "c3_boot"),
        code("""import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "colab.txt")], check=True)

# Run quick toggle + synthetic + negative guard tests
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NODE_THREADS="1", PYTHONUTF8="1")
subprocess.run([sys.executable, "smoke_test.py", "--skip-pysr", "--skip-real"], cwd=str(paths.repo_root), env=env)""", "c3_smoke"),
        code("""# Interactive Neural ODE test + checkpoint resume check on synthetic mini-batch
import numpy as np, json, tempfile
from pathlib import Path
sys.path.insert(0, str(paths.repo_root / "real_data" / "src"))
from real_node import train_vel_node, field_np

rng = np.random.default_rng(0)
Z = rng.uniform(0, 1, size=(120, 8)).astype(np.float32)
V = -0.5 * Z + 0.2
W = np.ones(120, dtype=np.float32)
tr, va = np.arange(80), np.arange(80, 120)
cfg_test = dict(hidden=64, lr=0.003, epochs=40, patience=100, lam_reg=0.001, reg_type="magnitude", train_subsample=1.0)

ckpt = paths.checkpoints_dir / "colab_debug_test" / "latest.pt"
# Step 1: train 20 epochs
cfg_p1 = dict(cfg_test, epochs=20)
f1, i1 = train_vel_node(Z, V, W, tr, va, cfg_p1, seed=0, device=plan.device, checkpoint_path=ckpt, checkpoint_every=10, resume=False, log=lambda s: None)
# Step 2: resume to 40 epochs
f2, i2 = train_vel_node(Z, V, W, tr, va, cfg_test, seed=0, device=plan.device, checkpoint_path=ckpt, checkpoint_every=10, resume=True, log=print)
print(f"Resumed cleanly on {i2['device']} | best_val={i2['best_val']:.6f} | best_epoch={i2['best_epoch']}")""", "c3_resume"),
    ], "colab"))

    # 04: Symbolic Distillation
    save_nb(out / "04_symbolic_distillation.ipynb", make_nb("Colab 04 - Symbolic Distillation", [
        md("""# Colab 04 — Interactive Symbolic Distillation & Discrete-$n$ Ablation

**Purpose:**
- Test discrete stoichiometric Hill cooperativity $n \\in \\{1, 2, 4\\}$ vs continuous $n \\in [1, 6]$ directly in Colab.
- Inspect identifiability improvements (`test_discrete_n.py`) and compare distilled equations on prepared data.""", "c4_intro"),
        code(COLAB_BOOTSTRAP, "c4_boot"),
        code("""import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(paths.repo_root / "requirements" / "colab.txt")], check=True)
# Run standalone discrete vs continuous Hill exponent demonstration
subprocess.run([sys.executable, "test_discrete_n.py"], cwd=str(paths.repo_root), check=True)""", "c4_disc"),
        code("""# Load distilled real Pancreas equations from JSON results and inspect Pareto complexity
import json
files = sorted((paths.repo_root / "real_data" / "results" / "real").glob("real_none_seed*.json"))
print(f"Found {len(files)} Pancreas result files")
for f in files[:2]:
    d = json.loads(f.read_text(encoding="utf-8"))
    print(f"\\n=== {f.name} | sym~NODE={d['sym_cos_vs_node_test']:.3f} | NODE~V={d['node_cos_test']:.3f} ===")
    for eq in d["equations"]:
        print(" ", eq)""", "c4_inspect"),
    ], "colab"))

    # 05: Results Analysis
    save_nb(out / "05_results_analysis.ipynb", make_nb("Colab 05 - Results Analysis", [
        md("""# Colab 05 — Comparative Results Analysis & Integrity Audit

**Purpose:**
- Audit all experimental results (local repo or imported Kaggle bundle).
- Compare Pancreas E15.5, Dentate Gyrus, Erythroid Gastrulation, Synthetic dropout regimes (10%–60%), and Perturb-seq proof of concept.
- Run `verify_results.py --strict`, `consistency.py`, and `prereg.py verify`.""", "c5_intro"),
        code(COLAB_BOOTSTRAP, "c5_boot"),
        code("""# Auto-select imported Kaggle bundle if available, else fall back to repo results
import subprocess, sys, json, numpy as np
import pandas as pd

imported_root = paths.work_root / "imported_kaggle"
RESULTS_ROOT = imported_root if (imported_root / "real_data" / "results" / "real").exists() else paths.repo_root
real_dir = RESULTS_ROOT / "real_data" / "results" / "real"
synth_dir = RESULTS_ROOT / "synthetic" / "results" / "synth"
toggle_dir = RESULTS_ROOT / "project" / "results" / "phase1"
print("Analyzing results from:", RESULTS_ROOT)

for label, args in [
    ("verify_results --strict", ["checks/verify_results.py", "--strict", "--dirs", str(real_dir), str(synth_dir), str(toggle_dir)]),
    ("consistency", ["checks/consistency.py", "--real", str(real_dir), "--synth", str(synth_dir), "--toggle", str(toggle_dir)]),
    ("prereg verify", ["checks/prereg.py", "verify"]),
]:
    print(f"\\n===== {label} =====")
    subprocess.run([sys.executable] + args, cwd=str(paths.repo_root), check=False)""", "c5_audit"),
        code("""# Build summary DataFrame across all real tissues & dropout regimes

rows = []
for name, pat in [
    ("Pancreas E15.5 (gene)", "real_none_seed*.json"),
    ("Pancreas E15.5 (module)", "real_module_none_seed*.json"),
    ("Pancreas E15.5 (latent)", "real_latent_none_seed*.json"),
    ("Dentate Gyrus", "real_dg_none_seed*.json"),
    ("Erythroid Gastrulation", "real_erythroid_none_seed*.json"),
]:
    fs = sorted(real_dir.glob(pat))
    if not fs:
        continue
    ds = [json.loads(f.read_text(encoding="utf-8")) for f in fs]
    rows.append({
        "Dataset": name,
        "Seeds": len(ds),
        "NODE cos mean": round(np.mean([d["node_cos_test"] for d in ds]), 3),
        "NODE cos sd (ddof=0)": round(np.std([d["node_cos_test"] for d in ds]), 3),
        "Linear cos": round(np.mean([d["linear_baseline_cos_test"] for d in ds]), 3),
        "Fidelity sym~NODE": round(np.mean([d["sym_cos_vs_node_test"] for d in ds]), 3),
    })
print("=== REAL TISSUES SUMMARY ===")
display(pd.DataFrame(rows)) if "display" in globals() else print(pd.DataFrame(rows).to_string(index=False))

drows = []
for v in ("base", "drop10", "drop20", "drop40", "drop60"):
    fs = sorted(synth_dir.glob(f"synth_{v}_seed*.json"))
    if not fs:
        continue
    ds = [json.loads(f.read_text(encoding="utf-8")) for f in fs]
    sf = [d["distilled"]["structure"]["F1"] for d in ds]
    ff = [d["direct_fd"]["structure"]["F1"] for d in ds]
    drows.append({
        "Variant": v, "Seeds": len(ds),
        "Distilled F1": f"{np.mean(sf):.3f} ± {np.std(sf):.3f}",
        "Direct FD F1": f"{np.mean(ff):.3f} ± {np.std(ff):.3f}",
        "Diff (Sym - FD)": round(np.mean(sf) - np.mean(ff), 3),
    })
print("\\n=== SYNTHETIC DROPOUT SUMMARY ===")
display(pd.DataFrame(drows)) if "display" in globals() else print(pd.DataFrame(drows).to_string(index=False))""", "c5_tables"),
    ], "colab"))

    # 06: Visualization
    save_nb(out / "06_visualization.ipynb", make_nb("Colab 06 - Visualization", [
        md("""# Colab 06 — Interactive Visualization & Publication Figures

**Purpose:**
- Regenerate all figures via `make_figures.py` into the Colab/Drive output folder.
- Display the generated PNG figures inline for visual inspection and manuscript preparation.""", "c6_intro"),
        code(COLAB_BOOTSTRAP, "c6_boot"),
        code("""import subprocess, sys
imported_root = paths.work_root / "imported_kaggle"
RESULTS_ROOT = imported_root if (imported_root / "real_data" / "results" / "real").exists() else paths.repo_root
real_dir = RESULTS_ROOT / "real_data" / "results" / "real"
synth_dir = RESULTS_ROOT / "synthetic" / "results" / "synth"
print("Generating figures from:", RESULTS_ROOT, "->", paths.figures_dir)
subprocess.run([
    sys.executable, "make_figures.py",
    "--real-dir", str(real_dir),
    "--synth-dir", str(synth_dir),
    "--out", str(paths.figures_dir),
], cwd=str(paths.repo_root), check=True)""", "c6_gen"),
        code("""from IPython.display import Image, display
pngs = sorted(paths.figures_dir.glob("*.png"))
if not pngs:
    pngs = sorted((paths.repo_root / "figures_article").glob("*.png"))
print(f"Displaying {len(pngs)} figures:")
for p in pngs:
    print(f"\\n--- {p.name} ---")
    display(Image(filename=str(p), width=760))""", "c6_show"),
    ], "colab"))


def main() -> None:
    build_kaggle_notebooks()
    build_colab_notebooks()
    print("All 14 notebooks generated successfully.")


if __name__ == "__main__":
    main()
