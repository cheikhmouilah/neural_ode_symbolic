"""
Exploratory coupled (u, s) analysis on real scRNA-seq data.

This velocity-only implementation does not independently identify the
transcription function. It is retained as an exploratory limitation study.
The historical Perturb-seq benchmark was retired because it embedded
response vectors instead of loading experimental measurements.
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'real_data' / 'src'))
import scanpy as sc
import scvelo as scv
from coupled_us_system import train_coupled_us_node, fit_coupled_hill_system, simulate_coupled_us
# Historical Perturb-seq benchmark disabled: previous code used hard-coded response vectors.

OUT_DIR = Path(os.environ.get("NEURAL_ODE_FIGURES_DIR", str(ROOT / "figures_article")))
DOCS_FIG = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DOCS_FIG.mkdir(parents=True, exist_ok=True)

def run_coupled_us_evaluation():
    print("=" * 75)
    print("EXPLORATORY ANALYSIS: COUPLED (u, s) MODEL — NOT BIOLOGICAL VALIDATION")
    print("=" * 75)
    
    # 1. Load real Pancreas scRNA-seq data (portable path resolution)
    data_path = os.environ.get("NEURAL_ODE_PANCREAS_H5AD", str(ROOT / "real_data" / "data" / "endocrinogenesis_day15.h5ad"))
    a = sc.read_h5ad(data_path)
    scv.pp.filter_and_normalize(a, min_shared_counts=20)
    tmp = a.copy()
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=2000, flavor='seurat')
    a = a[:, tmp.var['highly_variable'].values].copy()
    del tmp
    scv.pp.moments(a, n_pcs=30, n_neighbors=30)
    scv.tl.velocity(a, mode='deterministic')

    # Select the d=8 high-variance genes
    genes = ['Ghrl', 'Gnas', 'Ins2', 'Nnat', 'Chga', 'Clu', 'Isl1', 'Cpe']
    cols = [list(a.var_names).index(g) for g in genes]
    
    Ms = np.asarray(a.layers['Ms'][:, cols], float)
    Mu = np.asarray(a.layers['Mu'][:, cols], float)
    Vel = np.asarray(a.layers['velocity'][:, cols], float)

    scale_s = np.quantile(Ms, 0.99, axis=0)
    scale_u = np.quantile(Mu, 0.99, axis=0)
    
    S_norm = Ms / scale_s
    U_norm = Mu / scale_u
    Vel_norm = Vel / scale_s

    # Train coupled (u, s) Neural ODE
    print("Training coupled (u, s) Neural ODE field...")
    model, info = train_coupled_us_node(U_norm, S_norm, Vel_norm, cfg=dict(hidden=64), epochs=250)
    beta = info['beta']
    gamma = info['gamma']
    print(f"Estimated effective beta parameters (not independently calibrated): {[round(float(b), 3) for b in beta]}")
    print(f"Estimated effective gamma parameters (not independently calibrated): {[round(float(g), 3) for g in gamma]}")

    # Fit explicit Hill transcription laws alpha_i(s)
    hill_models = fit_coupled_hill_system(U_norm, S_norm, genes, beta, gamma)
    print("\nExploratory quasi-steady proxy equations (not validated regulatory laws):")
    for m in hill_models:
        print(f"  du_{m['gene']}/dt = {m['a']:.2f} * H_{m['typ']}(s_{m['regulator']}; K={m['K']}, n={m['n']}) + {m['a0']:.2f} - {m['beta']:.2f} * u_{m['gene']}")
        print(f"  ds_{m['gene']}/dt = {m['beta']:.2f} * u_{m['gene']} - {m['gamma']:.2f} * s_{m['gene']}  (in-sample proxy R2: {m['r2']:.3f})")

    # Simulate trajectory rollout in coupled (u, s) phase space
    u0 = U_norm.mean(0)
    s0 = S_norm.mean(0)
    t_span, U_traj, S_traj = simulate_coupled_us(hill_models, u0, s0, T=6.0, steps=100)

    # Plot phase portrait (u vs s) for key lineage genes (Ins2, Ghrl, Chga, Isl1)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), dpi=300)
    axes = axes.flatten()
    selected_idx = [2, 0, 3, 6] # Ins2, Ghrl, Nnat, Isl1
    
    for ax_idx, g_idx in enumerate(selected_idx):
        ax = axes[ax_idx]
        gname = genes[g_idx]
        # Empirical scatter
        ax.scatter(S_norm[::5, g_idx], U_norm[::5, g_idx], s=4, alpha=0.25, c='#7f7f7f', label='Single cells (scRNA-seq)')
        
        # Splicing nullcline: ds/dt = 0 => u = (gamma / beta) * s
        s_max = max(float(np.percentile(S_norm[:, g_idx], 99)), float(S_traj[:, g_idx].max())) * 1.1
        s_grid = np.linspace(0, s_max, 100)
        u_nullcline_s = (gamma[g_idx] / beta[g_idx]) * s_grid
        ax.plot(s_grid, u_nullcline_s, 'r--', lw=1.5, alpha=0.85, label=r'$\dot{s}=0$ nullcline ($u=\frac{\gamma}{\beta}s$)')

        # Transcription nullcline: du/dt = 0 => u = alpha(s) / beta
        hm = next((m for m in hill_models if m['gene'] == gname), None)
        if hm is not None:
            reg_idx = genes.index(hm['regulator'])
            s_reg_grid = s_grid if reg_idx == g_idx else np.full_like(s_grid, np.median(S_norm[:, reg_idx]))
            K, n, typ = hm['K'], hm['n'], hm['typ']
            h_grid = 1.0 / (1.0 + (s_reg_grid / K) ** n) if typ == 'rep' else (s_reg_grid / K) ** n / (1.0 + (s_reg_grid / K) ** n)
            alpha_grid = hm['a'] * h_grid + hm['a0']
            ax.plot(s_grid, alpha_grid / beta[g_idx], 'm:', lw=1.8, alpha=0.85, label=r'$\dot{u}=0$ nullcline ($u=\frac{\alpha(s)}{\beta}$)')

        # Continuous trajectory rollout
        ax.plot(S_traj[:, g_idx], U_traj[:, g_idx], color='#1f4e79', lw=2.5, label='Coupled (u, s) ODE Rollout')
        ax.plot(S_traj[0, g_idx], U_traj[0, g_idx], 'go', markersize=7, label='t=0 (Start)')
        ax.plot(S_traj[-1, g_idx], U_traj[-1, g_idx], 'rs', markersize=7, label='t=T (Attractor)')
        ax.set_xlabel(f'Mature Spliced mRNA s ({gname})', fontsize=9.5)
        ax.set_ylabel(f'Precursor Unspliced u ({gname})', fontsize=9.5)
        ax.set_title(f'Phase Portrait & Nullclines: {gname}', fontsize=10.5, fontweight='bold', color='#1f4e79')
        ax.set_xlim(-0.05, s_max)
        ax.set_ylim(-0.05, max(float(np.percentile(U_norm[:, g_idx], 99)), float(U_traj[:, g_idx].max())) * 1.2)
        ax.grid(True, linestyle='--', alpha=0.4)
        if ax_idx == 0:
            ax.legend(fontsize=7, loc='upper right')

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_coupled_us_phase_portraits.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, "fig_coupled_us_phase_portraits.pdf"))
    fig.savefig(os.path.join(DOCS_FIG, "fig_coupled_us_phase_portraits.png"), dpi=300)
    plt.close()
    print("Coupled (u, s) Phase Portrait Figure saved successfully.")
    return hill_models

def run_perturb_seq_evaluation():
    raise RuntimeError(
        "Disabled: the historical benchmark used hard-coded response vectors, "
        "not an experimental Perturb-seq matrix. No external validation result is available."
    )


if __name__ == "__main__":
    print("Running coupled (u, s) exploratory analysis only; no Perturb-seq benchmark is executed.")
    run_coupled_us_evaluation()
