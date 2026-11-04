"""Step 09 — sensor-noise robustness and low-resource deployment profile.

  python scripts/09_robustness_deploy.py
Needs step 05. Outputs:
  results/robustness.csv     metric vs noise multiplier (mean, SD over repeats) per model and task
  results/deployment.csv     model size, load time, single-prediction latency, batch throughput, peak memory
  figures/fig_robustness_binary, fig_robustness_multiclass
"""
import io
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.plots import color, label, save  # noqa: E402


def main(cfg):
    rb = cfg["robustness"]
    df = load_processed(cfg, "dedup")
    s = pd.read_csv(cfg.results / "holdout_split.csv")
    te = s.idx[s.set == "test"].values
    rng = np.random.default_rng(cfg["seed"])
    rob, dep = [], []
    for task in ["binary", "multiclass"]:
        X, y = xy(cfg, df, task)
        Xte, yte = X.iloc[te], y.iloc[te].values
        sd = np.array([rb["noise_sd"].get(f, 0) for f in X.columns])
        for p in sorted(cfg.models_path.glob(f"{task}_*.joblib")):
            m = p.stem.split("_", 1)[1]
            b = joblib.load(p)
            pipe, thr = b["pipe"], b["threshold"]
            for mult in rb["multipliers"]:
                vals = []
                for _ in range(rb["repeats"] if mult > 0 else 1):
                    Xn = Xte + rng.normal(0, 1, Xte.shape) * sd * mult
                    pr = pipe.predict_proba(Xn)
                    if task == "binary":
                        vals.append(((pr[:, 1] >= thr) & (yte == 1)).sum() / max(1, yte.sum()))
                    else:
                        vals.append(f1_score(yte, pr.argmax(1), average="macro"))
                extra = {}
                if task == "binary":
                    Xn = Xte + rng.normal(0, 1, Xte.shape) * sd * mult
                    extra["auc_single_draw"] = roc_auc_score(yte, pipe.predict_proba(Xn)[:, 1])
                rob.append({"task": task, "model": m, "multiplier": mult,
                            "metric": "sensitivity" if task == "binary" else "f1_macro",
                            "mean": float(np.mean(vals)), "sd": float(np.std(vals)), **extra})
            if task == "binary":
                dep.append(profile(m, b, p, Xte))
        R = pd.DataFrame([r for r in rob if r["task"] == task])
        fig, ax = plt.subplots(figsize=(4.6, 3.1))
        for m, g in R.groupby("model"):
            ax.errorbar(g.multiplier, g["mean"], yerr=g["sd"], color=color(m), label=label(m), lw=1.2, capsize=2)
        ax.set(xlabel="Noise level (× typical device error)",
               ylabel="High-risk sensitivity" if task == "binary" else "F1-macro",
               title=f"Robustness to sensor noise ({task})")
        ax.legend(fontsize=6, ncol=2)
        save(fig, cfg.figures, f"fig_robustness_{task}")
    pd.DataFrame(rob).to_csv(cfg.results / "robustness.csv", index=False)
    D = pd.DataFrame(dep)
    D.to_csv(cfg.results / "deployment.csv", index=False)
    log(f"deployment profile (binary models):\n{D.round(3).to_string(index=False)}")


def profile(m, bundle, path, Xte):
    buf = io.BytesIO()
    joblib.dump(bundle["pipe"], buf, compress=3)
    size_kb = buf.tell() / 1024
    t0 = time.perf_counter()
    joblib.load(path)
    load_ms = (time.perf_counter() - t0) * 1000
    pipe = bundle["pipe"]
    one = Xte.iloc[[0]]
    for _ in range(5):
        pipe.predict_proba(one)
    lat = []
    for _ in range(200):
        t0 = time.perf_counter()
        pipe.predict_proba(one)
        lat.append((time.perf_counter() - t0) * 1000)
    big = Xte.sample(1000, replace=True, random_state=0)
    t0 = time.perf_counter()
    pipe.predict_proba(big)
    thr = 1000 / (time.perf_counter() - t0)
    tracemalloc.start()
    pipe.predict_proba(big)
    peak = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    return {"model": m, "size_kb_compressed": size_kb, "load_ms": load_ms, "latency_ms_median": float(np.median(lat)),
            "latency_ms_p95": float(np.percentile(lat, 95)), "throughput_per_s": thr, "peak_mem_kb_1000_rows": peak}


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
