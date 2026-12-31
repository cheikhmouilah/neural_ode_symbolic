"""
Phase 2 — Lancer le pipeline erythroid sur 5 seeds.
À exécuter après que run_real_erythroid.py a été créé.
"""
import subprocess, sys, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
SCRIPT = ROOT / 'real_data' / 'scripts' / 'run_real_erythroid.py'
ENV = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')

print("Phase 2 — Erythroid dataset, 5 seeds")
print("=" * 50)

for seed in range(5):
    print(f"\n[seed={seed}]", flush=True)
    t = time.time()
    r = subprocess.run(
        [PYTHON, str(SCRIPT), '--seed', str(seed)],
        env=ENV,
        capture_output=False
    )
    print(f"  Exit code: {r.returncode} in {(time.time()-t)/60:.1f} min")

print("\nAll seeds done. Run checks/phase3_audit.py to verify.")
