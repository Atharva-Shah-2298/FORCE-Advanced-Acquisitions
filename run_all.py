"""Run every example and redraw the graphs of Fig. 2 from the stored results.   python run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("IVIM", "examples/ivim.py"), ("NEXI, SMEX, SANDIX, SANDI", "examples/exchange_soma.py"),
         ("QTI", "examples/qti.py"), ("Ex vivo", "examples/ex_vivo.py"),
         ("Fig. 2 graphs", "paper/figures/panels_fig2.py")]

if __name__ == "__main__":
    results = []
    for name, script in STEPS:
        print(f"\n=== {name} ({script})", flush=True)
        t = time.time()
        code = subprocess.run([sys.executable, Path(script).name], cwd=(ROOT / script).parent).returncode
        results.append((name, code, time.time() - t))
    print("\n=== Summary")
    for name, code, s in results:
        print(f"{'OK    ' if code == 0 else 'FAILED'} {name} ({s:.0f} s)")
    print("Images: examples/output/ and paper/figures/panels/")
    raise SystemExit(any(code for _, code, _ in results))
