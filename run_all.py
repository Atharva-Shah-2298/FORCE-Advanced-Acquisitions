"""Simulate, match and compare every model at the settings of the paper.   python run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, **kwargs):
    print(f"\n=== {script}", flush=True)
    t = time.time()
    code = subprocess.run([sys.executable, Path(script).name], cwd=(ROOT / script).parent, **kwargs).returncode
    results.append(f"{'OK    ' if code == 0 else 'FAILED'} {script} ({time.time() - t:.0f} s)")
    return code == 0


if __name__ == "__main__":
    results = []
    for model in ("ivim", "exchange_soma", "qti", "ex_vivo"):
        all(run(f"{model}/{step}.py") for step in ("simulate", "match", "compare"))  # stops a model at its first failure
    run("paper/figures/panels_fig2.py", stdout=subprocess.DEVNULL)
    print("\n=== Summary", *results, sep="\n")
    raise SystemExit(any(r.startswith("FAILED") for r in results))
