# Distilling Cooperative Hill Kinetics from Neural Ordinary Differential Equations on Single-Cell Velocity Fields

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Verification](https://img.shields.io/badge/JSON%20Audit-183%2F183%20OK-brightgreen.svg)](checks/verify_results.py)
[![Consistency](https://img.shields.io/badge/Physical%20Checks-15%2F15%20PASS-brightgreen.svg)](checks/consistency.py)
[![Protocol](https://img.shields.io/badge/Protocol-Internally%20Versioned-orange.svg)](docs/PREREGISTRATION_CHRONOLOGY_AUDIT.md)
[![Manuscript](https://img.shields.io/badge/Manuscript-Revision%20In%20Progress-lightgrey.svg)](docs/ARTICLE_FINAL_IEEE_8PAGES.md)

Research code for evaluating a two-stage workflow that fits an autonomous neural vector field to scRNA-seq velocity estimates and distills that field into additive Hill-type equations. The repository contains both positive and negative results; the current evidence does not establish causal regulatory mechanisms or a general advantage of the Neural ODE stage.

---

## Table of Contents

1. [Scientific Background & Motivation](#1-scientific-background--motivation)
2. [Methodology & Architecture](#2-methodology--architecture)
3. [Key Empirical Results & Transparent Reporting](#3-key-empirical-results--transparent-reporting)
4. [Repository Structure](#4-repository-structure)
5. [Installation & Environment Setup](#5-installation--environment-setup)
6. [Reproducibility & Verification Suites (Zero-Trust Pipeline)](#6-reproducibility--verification-suites-zero-trust-pipeline)
7. [Running the Experiments](#7-running-the-experiments)
8. [Adapting to Custom scRNA-seq Datasets](#8-adapting-to-custom-scrna-seq-datasets)
9. [Official Manuscript & Documentation](#9-official-manuscript--documentation)
10. [Cloud Execution (Kaggle, Google Colab, Oracle Cloud)](#10-cloud-execution-kaggle-google-colab-oracle-cloud)
11. [Data Availability & Provenance](#11-data-availability--provenance)
12. [Citation](#12-citation)

---

## 1. Scientific Background & Motivation

Inferring continuous-time gene regulatory network (GRN) dynamics from cross-sectional single-cell RNA sequencing (scRNA-seq) data is an underdetermined inverse problem. Because single-cell sequencing requires cell lysis, longitudinal time series cannot be directly observed from individual cells. RNA velocity infers local instantaneous direction vectors by comparing spliced ($s$) and unspliced ($u$) mRNA abundances under steady-state assumptions.

However, existing approaches face three critical challenges:
1. **Black-box representations:** Neural Ordinary Differential Equations (Neural ODEs) can parameterize vector fields continuously, but their weight matrices cannot be translated directly into biochemical rate constants or mechanistic logic.
2. **Parameter sloppiness and non-identifiability:** Fitting unconstrained Hill functions with continuous exponents $n \in [1, 6]$ produces extreme collinearity between activation thresholds $K$ and cooperativity exponents $n$, leading to synthetic parameter errors as high as $44.1\%$.
3. **Transcriptional dynamics and identifiability:** A coupled unspliced–spliced model can represent transcription and splicing compartments, but velocity-only supervision in this repository does not independently identify the transcription term; this analysis is therefore excluded from biological conclusions.

The repository evaluates a Neural ODE followed by support-constrained Hill distillation. The main real-data configuration uses continuous Hill-exponent refinement over $n \in [1,6]$; discrete $n \in \{1,2,4\}$ is explored in a separate synthetic stress test. The coupled $(u,s)$ analysis is not retained as evidence for a biological transcription mechanism. The repository's preregistration ledger is internally versioned and is not an independently time-stamped public registration.

---

## 2. Methodology & Architecture

The workflow has four stages:

```
TIER 1 — AnnData checks, moment preparation, scaling and Voronoi-block split
   ↓
TIER 2 — Autonomous MLP fitted to confidence-weighted scVelo velocity targets
   ↓
TIER 3 — Support-sampled Hill library; greedy NNLS screening and bounded TRF refinement
   ↓
TIER 4 — Symbolic-model equilibria, local stability and boundedness diagnostics
```

The real-pancreas fit uses continuous exponent refinement ($n\in[1,6]$). Discrete exponents $n\in\{1,2,4\}$ are used only in separate synthetic stress tests and in the exploratory coupled-model script. For the main real-data Neural ODE, the objective is confidence-weighted squared velocity matching plus a magnitude penalty; the real-data solver's adaptive ODE integration is used for subsequent rollouts, not as a trajectory-supervision loss.

### Mathematical Formulation
For target gene $i$, the additive Hill representation is
$$\frac{dz_i}{dt}=a_{i0}+\sum_k a_{ik}H^{\sigma_k}(z_{j_k};K_k,n_k)-\gamma_i z_i,$$
with non-negative production coefficients and degradation rate. These are effective state-space equations fitted to velocity-derived targets, not validated causal mechanisms.

---

## 3. Key Empirical Results & Transparent Reporting

The JSON ledger is an **internally versioned project record**, not an externally timestamped preregistration. Its declared freeze field is 2026-11-11 20:24:05 UTC, but the first Git commit adding the ledger is dated 2026-11-22 08:02:25 UTC. The 60% dropout results were committed before the second amendment that records that variant. See [the chronology audit](docs/PREREGISTRATION_CHRONOLOGY_AUDIT.md).

### Selected real-data results

| Dataset | Model / metric | Mean test cosine ± population SD | Interpretation |
|---|---|---:|---|
| Pancreas E15.5 | Neural ODE vs. measured scVelo velocity | 0.520 ± 0.030 | Below affine linear comparator (0.588) |
| Pancreas E15.5 | Affine linear vs. measured scVelo velocity | 0.588 | Existing five-seed baseline |
| Pancreas E15.5 | Direct Hill fit to measured scVelo velocity | 0.575 ± 0.070 | Post-hoc output; its validation split differs from the Neural ODE split |
| Pancreas E15.5 | Distilled Hill vs. measured velocity | 0.519 ± 0.040 | Distillation fidelity to Neural ODE is 0.880 ± 0.031 |
| Dentate gyrus | Neural ODE vs. measured velocity | 0.592 ± 0.038 | Below affine linear comparator (0.634) |
| Dentate gyrus | Direct Hill fit to measured velocity | 0.632 ± 0.020 | Post-hoc output; not a matched comparison |
| Dentate gyrus | Distilled Hill vs. Neural ODE | 0.953 ± 0.026 | Field fidelity, not biological validation |
| Erythroid lineage | Neural ODE vs. measured velocity | 0.467 ± 0.026 | Below affine linear comparator (0.516) |
| Erythroid lineage | Direct Hill fit to measured velocity | 0.541 ± 0.005 | Post-hoc output; not a matched comparison |
| Erythroid lineage | Distilled Hill vs. Neural ODE | 0.939 ± 0.009 | Field fidelity, not biological validation |

**Interpretation:** Direct Hill fits on measured velocities already exist in the stored result JSONs, but their validation procedure differs from the Neural ODE procedure. They are an important post-hoc ablation, not a fair basis for claiming that direct fitting is superior. A new matched-split experiment is defined in [the protocol](docs/FAIR_DIRECT_HILL_VS_NODE_PROTOCOL.md) and implemented in `real_data/scripts/run_fair_direct_vs_node.py` (once added to the branch).

### Reproducible matched post-hoc comparison

The common-split audit runner compares direct Hill identification (weighted and unweighted), a 64-unit Neural ODE, a 16-unit MLP, weighted/unweighted affine baselines, and Hill distillation. See [the protocol](docs/FAIR_DIRECT_HILL_VS_NODE_PROTOCOL.md), [Colab execution guide](docs/FAIR_DIRECT_HILL_VS_NODE_COLAB.md), and [five-seed audit summarizer](real_data/scripts/summarize_fair_direct_vs_node.py). These scripts do not make the comparison preregistered.

### Selected synthetic results

| Benchmark | Result | Status / interpretation |
|---|---:|---|
| Core synthetic structure recovery | $F_1=0.778$ | Below direct finite differences (0.887) and Weak-SINDy (0.864) |
| Continuous Hill-parameter error | 44.1% | Did not meet the internally specified 25% target |
| Discrete-exponent toy calibration | 0.6% | One noisy single-equation realization; exploratory and not comparable to multi-gene S2 |
| 10% dropout | 0.483 ± 0.087 vs. FD 0.280 | Exploratory advantage for distillation |
| 20% dropout | 0.430 ± 0.130 vs. FD 0.123 | Exploratory advantage for distillation |
| 40% dropout | 0.212 ± 0.099 vs. FD 0.246 ± 0.090 | The recorded criterion required a >0.05 advantage; **not met** |
| 60% dropout | 0.237 ± 0.093 vs. FD 0.161 ± 0.096 | Post-hoc exploratory result; the second amendment followed the result commit |
| Grönwall numerical check | 70/70 sampled checks passed | Very loose sampled bound; not a uniform error certificate |

The former coupled $(u,s)$ $R^2$ values and the former 71.4% Perturb-seq concordance are not reported as empirical findings. The coupled model's transcription target was a quasi-steady proxy derived from the same expression measurements. The retired Perturb-seq implementation used hard-coded response vectors rather than an experimental matrix; its evaluator, outputs and manuscript claims have been withdrawn from this branch. Neither supports an independent biological validation claim.

---
## 4. Repository Structure

```
neural_ode_symbolic/
├── checks/                     # Cryptographic verification & consistency test suites
│   ├── common.py               # Shared I/O, hash algorithms, recursive tree traversal
│   ├── consistency.py          # 15 automated physical consistency & monotonicity tests
│   ├── make_report.py          # Generates formatted report from raw JSON outputs
│   ├── prereg.py               # SHA-256 internal-ledger consistency checker
│   └── verify_results.py       # Strict integrity auditor for all 183 JSON files
├── docs/                       # Official manuscript, technical annexes & guides
│   ├── Article_IEEE_8pages_corrige.docx # Historical Word draft; not for submission
│   ├── ARTICLE_FINAL_IEEE_8PAGES.md     # Full-text Markdown mirror
│   ├── GUIDE_PYSR.md           # Julia & PySR installation and benchmarking guide
│   ├── GUIDE_TEST.md           # Machine verification and test protocol
│   ├── RAPPORT_COMPLET_PROJET.md # Full project technical documentation
│   ├── annexes/                # Mathematical proofs & algorithm pseudo-code
│   │   ├── algorithmes.md
│   │   ├── demonstrations_mathematiques.md
│   │   └── protocole_reproductibilite.md
│   ├── figures/                # Documentation figures
│   └── tables/                 # Documentation tables
├── figures_article/            # Publication-grade vector figures (PDF & high-res PNG)
├── project/                    # Phase 1: Bistable Toggle Switch benchmark
│   ├── configs/                # Experiment configurations
│   ├── results/phase1/         # 45 validated JSON runs
│   └── src/                    # Toggle simulation, Neural ODE, Hill identification
├── real_data/                  # Real scRNA-seq pipelines (Pancreas, Dentate Gyrus, Erythroid)
│   ├── configs/                # Internally versioned JSON configurations (SHA-256 pinned)
│   ├── results/real/           # 48 validated JSON runs across mouse tissues
│   ├── scripts/                # Execution runners incl. matched post-hoc comparison
│   └── src/                    # Voronoi partitioning, Neural ODE, TRF distillation, coupled (u, s)
├── sergio_validation/          # 100-gene synthetic GRN validation using SERGIO
│   ├── SERGIO/                 # Clean submodule patched for NumPy 2.x compatibility
│   └── validate.py             # Simulation and validation script
├── synthetic/                  # 15 synthetic multi-gene benchmark variants
│   ├── configs/                # Synthetic configurations
│   ├── results/synth/          # 85 validated JSON runs (noise, dropout, misspecification)
│   └── src/                    # Synthetic generators, Weak-SINDy, PySR, Grönwall verification
├── datasets.json               # URLs, destination paths, and SHA-256 digests for raw datasets
├── environment.yml             # Conda / Mamba environment definition
├── PREREGISTRATION.json        # Internal ledger with separate Git chronology audit
├── requirements.txt            # Python dependencies for pip
├── run_advanced_benchmarks.py  # Exploratory coupled (u, s) runner; Perturb-seq disabled
├── run_phase1_dropout.py       # 4-level dropout benchmark runner (10%, 20%, 40%, 60%)
├── run_phase2_erythroid.py     # 5-seed Erythroid gastrulation runner
├── setup_all.py                # Setup, environment checker, and dataset downloader
├── smoke_test.py               # Non-regression test suite
└── make_figures.py             # Regenerates all manuscript figures (.pdf, .png) and tables (.tex, .csv)
```

---

## 5. Installation & Environment Setup

### System Prerequisites
- **Operating System:** Windows 10/11 (64-bit), Linux (Ubuntu 20.04+), or macOS (Apple Silicon / Intel).
- **Python:** Version **3.10 to 3.14** (64-bit).
- **Memory & Storage:** Minimum 8 GB RAM (16 GB recommended), ~10 GB free disk space.
- **Optional:** Julia 1.9+ (only required if running open-ended Pareto PySR searches).

### Quick Setup

```bash
# 1. Clone the repository
git clone https://github.com/cheikhmouilah/neural_ode_symbolic.git
cd neural_ode_symbolic

# 2. Create and activate a clean virtual environment
python -m venv .venv

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify environment and download verified single-cell datasets
python setup_all.py
```

*Windows Note:* For clean UTF-8 console output in PowerShell:
```powershell
$env:PYTHONUTF8=1
```

---

## 6. Reproducibility & Verification Suites (Zero-Trust Pipeline)

The repository provides automated verification scripts to audit every result without having to recompute hundreds of hours of ODE integrations.

### Step 1: Strict JSON Audit (183/183 Files)
Verifies that all 183 experimental result files exist, are parseable, contain no `NaN`/`Inf` values, and strictly match configuration hashes:
```bash
python checks/verify_results.py --strict
# Expected output: 183 fichier(s) examines : 183 OK, 0 avertissement(s), 0 echec(s)
```

### Step 2: Physical Consistency Checks (15/15 Passed)
Evaluates 15 physical monotonicities (e.g., noise degrades scores, data scaling improves fields, shuffled controls collapse, Grönwall error bounds hold):
```bash
python checks/consistency.py
# Expected output: 15 controle(s) : 0 echec(s), 0 non evalue(s)
```

### Step 3: Internal Ledger Consistency Check
Checks configuration files against the internally versioned ledger; it does not prove an independent timestamp:
```bash
python checks/prereg.py verify
# Checks hashes against the internally versioned ledger; not an external timestamp proof
```

### Step 4: Non-Regression Smoke Test
Runs a fast end-to-end integration pass over simulated toggle switches, real data preparation, and ODE architectures:
```bash
python smoke_test.py --skip-pysr
# Expected output: === RESUME SMOKE TEST : 16/16 REUSSIS ===
```

---

## 7. Running the Experiments

To reproduce specific experimental figures and benchmarks:

### Phase 1 — Dropout Robustness Benchmark
Runs the original 10% and 20% settings and later 40%/60% variants against direct finite differences. The 40% criterion was not met; the 60% results are post-hoc relative to the second amendment:
```bash
python run_phase1_dropout.py
```

### Phase 2 — Erythroid Gastrulation Lineage
Runs 5 seeds at 600 epochs with Voronoi block partition splits on the mouse erythroid differentiation lineage ($N=9{,}815$ cells):
```bash
python run_phase2_erythroid.py
```

### Phase 3 — Exploratory coupled $(u, s)$ script
This script remains exploratory and its fitted transcription terms are not reported as biological validation. The historical Perturb-seq implementation has been disabled because its response arrays were hard-coded rather than loaded from an experimental dataset:
```bash
python run_advanced_benchmarks.py
```

### Sensitivity Sweeps & Misspecification Analysis
```bash
# 5-seed regularization parameter sweep (lambda_reg) on Pancreas E15.5
python experiment_lambda_sweep_5seeds.py

# Exponent misspecification analysis (true exponents n=1.5 and n=3.0 outside the grid)
python experiment_discrete_n_misspecification.py
```

### Regenerating All Manuscript Figures and Tables
Regenerates all publication figures in `figures_article/` (vector PDF and high-resolution 300 DPI PNG) along with summary CSV and LaTeX tables:
```bash
python make_figures.py
```

---

## 8. Adapting to Custom scRNA-seq Datasets

To apply this pipeline to a new single-cell dataset:

1. **Format Input AnnData (`.h5ad`):**
   Ensure your AnnData object contains spliced moments in `adata.layers['Ms']` and unspliced moments in `adata.layers['Mu']`, along with velocity vectors computed via scVelo (`adata.layers['velocity']`).
2. **Create a Configuration File:**
   Add a JSON configuration in `real_data/configs/my_dataset.json`:
   ```json
   {
     "dataset": "my_dataset",
     "h5ad_file": "path/to/my_dataset.h5ad",
     "n_genes": 8,
     "n_neighbors": 30,
     "n_voronoi_blocks": 60,
     "split_ratios": [0.6, 0.2, 0.2],
     "node_epochs": 600,
     "lr": 0.003,
     "lambda_reg": 0.001,
     "discrete_n": [1.0, 2.0, 4.0]
   }
   ```
3. **Execute the Pipeline:**
   ```bash
   python -m real_data.scripts.run_real --config real_data/configs/my_dataset.json --seed 0
   ```

---

## 9. Official Manuscript & Documentation

The manuscript is under scientific revision and is **not currently ready for submission**. The files linked below are historical repository artifacts, not the corrected second-review draft. See the [second-review correction status](docs/REVIEW2_CORRECTIONS_STATUS.md), [matched-comparison protocol](docs/FAIR_DIRECT_HILL_VS_NODE_PROTOCOL.md), and [preregistration chronology audit](docs/PREREGISTRATION_CHRONOLOGY_AUDIT.md): 
- **Master IEEE Document (.docx):** [`docs/Article_IEEE_8pages_corrige.docx`](docs/Article_IEEE_8pages_corrige.docx)  
  *Historical draft only. It predates the second-review corrections and must not be submitted without reconciliation.*
- **Markdown Full-Text Mirror:** [`docs/ARTICLE_FINAL_IEEE_8PAGES.md`](docs/ARTICLE_FINAL_IEEE_8PAGES.md)  
  *Historical manuscript mirror; several claims are superseded by the chronology and direct-Hill audits.*
- **Mathematical Annexes:** [`docs/annexes/`](docs/annexes/)  
  *Contains formal proofs for Proposition 1 (Grönwall trajectory bound), algorithm pseudo-codes, and the complete reproducibility protocol.*

---

## 10. Cloud Execution (Kaggle, Google Colab, Oracle Cloud)

A single shared portable runtime (`cloud_core/`) enables running the **exact same scientific code** without relying on a local PC:

| Platform | Role | Artifacts | Step-by-Step Guide |
| :--- | :--- | :--- | :--- |
| **Kaggle Notebooks** | Primary platform for trainings & heavy campaigns | `notebooks/kaggle/01..06_*.ipynb`, `requirements/kaggle.txt` | [`GUIDE_KAGGLE.md`](GUIDE_KAGGLE.md) |
| **Google Colab** | Debugging, interactive distillation, analysis & visualization | `notebooks/colab/01..06_*.ipynb`, `requirements/colab.txt` | [`GUIDE_COLAB.md`](GUIDE_COLAB.md) |
| **Oracle Cloud (OCI Always Free)** | CPU-only Linux tasks, Docker & persistent `systemd` workers | `deploy/oci/`, `requirements/oci.txt` | [`GUIDE_ORACLE_CLOUD.md`](GUIDE_ORACLE_CLOUD.md) |

### Key Cloud Architecture Components
- **`cloud_core/`**: `pathlib` path resolution, hardware/RAM/CUDA detection, atomic checkpoints & exact mid-training resumption, structured JSONL logging, and SHA-256-verified `.tar.gz` bundle transfer (`scripts_cloud/bundle_cli.py`).
- **`configs/platforms/`**: Platform execution defaults (`local.json`, `kaggle.json`, `colab.json`, `oci.json`) kept separate from the internal project ledger and post-hoc platform settings.
- **Audit & Migration Reports**: [`AUDIT_REPORT.md`](AUDIT_REPORT.md) and [`MIGRATION_REPORT.md`](MIGRATION_REPORT.md).

### Quick Environment Check & Bundle Sync
```bash
# Detect platform, CPU, RAM, disk, PyTorch/CUDA, and safe worker plan
python scripts_cloud/check_env.py

# Export results, checkpoints, figures & logs to a SHA-256-verified bundle (excludes .h5ad)
python scripts_cloud/bundle_cli.py export --out bundles/run_bundle.tar.gz --note "Kaggle campaign"

# Import & verify a bundle on Colab, OCI, or local workstation
python scripts_cloud/bundle_cli.py import --bundle run_bundle.tar.gz --dest ./imported_results
```

### Oracle Cloud (Docker)
```bash
docker compose -f deploy/oci/docker-compose.yml build
docker compose -f deploy/oci/docker-compose.yml up
```

---

## 11. Data Availability & Provenance

All single-cell datasets are public and verified via cryptographic checksums:
1. **Mouse Pancreas E15.5** ($N=3{,}696$ cells): Bastidas-Ponce et al., *Development* 2019.  
   SHA-256: `9e3e459eca00ba06b496ec80def32941b5b2889918720e3e7aa6ffb811fbe7c6`.
2. **Mouse Dentate Gyrus** ($N=2{,}930$ cells): Hochgerner et al., *Nature Neuroscience* 2018.  
   SHA-256: `6fbf1ec64e0fba6d18d14bc342b3ba2aab8133972c1e50cb2cb717d4cc336871`.
3. **Mouse Erythroid Gastrulation** ($N=9{,}815$ cells): Pijuan-Sala et al., *Nature* 2019.  
   SHA-256: `f07c3f0c79832981ee7af984cca7fc4974200d571aa6c9ecb2e147653d461283`.
4. **Perturb-seq:** No processed Perturb-seq matrix or validated response-profile benchmark is included in this repository. Replogle et al. and Norman et al. are background references only; no Perturb-seq validation result is claimed.

---

## 12. Citation

If you use this repository, pipeline, or benchmark in your academic work, please cite:

```bibtex
@article{mouilah2026distilling,
  author    = {Mouilah, Cheikh and Contributors},
  title     = {Distilling Cooperative Hill Kinetics from Neural Ordinary Differential Equations on Single-Cell Velocity Fields},
  journal   = {IEEE/ACM Transactions on Computational Biology and Bioinformatics},
  year      = {2026},
  note      = {Manuscript under review; protocol is internally versioned and the repository contains post-hoc audit corrections. Code: https://github.com/cheikhmouilah/neural_ode_symbolic}
}
```

---

## License

This project is open-source software licensed under the [MIT License](https://opensource.org/licenses/MIT).
