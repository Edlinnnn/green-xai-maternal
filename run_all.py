"""Run the whole pipeline in order.

  python run_all.py                                 # full journal run (hours)
  python run_all.py --fast                          # minutes, tiny settings — check that everything works
  python run_all.py --config config_demo.yaml --fast  # on synthetic data (after 00_download.py --synthetic)
  python run_all.py --from 05                       # resume from a step
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["01_audit", "02_benchmark_cv", "03_stats", "04_green", "05_holdout_final", "06_explain",
         "07_phenotypes", "08_fairness", "09_robustness_deploy", "10_external", "11_make_tables"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--from", dest="start", default="01")
    a = ap.parse_args()
    t_all = time.time()
    for s in STEPS:
        if s[:2] < a.start:
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / f"{s}.py"), "--config", a.config] + (["--fast"] if a.fast else [])
        print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step {s} failed (exit {r.returncode}). Fix it, then resume with: python run_all.py --from {s[:2]}")
        print(f"<<< {s} done in {time.time() - t0:.0f}s")
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min. Tables: tables/, figures: figures/")
