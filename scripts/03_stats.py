"""Step 03 — statistics on the nested-CV results.

  python scripts/03_stats.py
Outputs:
  results/summary_<variant>_<task>.csv      mean, SD and 95% CI per model and metric
  results/stats_<variant>_<task>.json       Friedman test, best model, pairwise tests (Holm-corrected)
  results/nemenyi_<variant>_<task>.csv      post-hoc p-value matrix
  results/delong_<variant>_binary.csv       DeLong AUC tests on out-of-fold predictions
  results/leakage_inflation.csv             full (duplicates) vs dedup — the "inflation" table
  figures/fig_cd_<variant>_<task>.png       critical-difference diagram
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.metrics import corrected_resampled_ttest, delong_test, mcnemar, mean_ci  # noqa: E402
from gxai.plots import label, save  # noqa: E402

METRICS = {
    "multiclass": ["accuracy", "balanced_accuracy", "f1_macro", "auc_ovr_macro", "mcc", "recall_high", "brier_multi"],
    "binary": ["sensitivity", "specificity", "ppv", "npv", "f2", "auc", "average_precision", "brier", "ece",
               "sensitivity@0.5", "specificity@0.5"],
}
PRIMARY = {"multiclass": "f1_macro", "binary": "auc"}


def summarise(df, task):
    rows = []
    for m, g in df.groupby("model"):
        r = {"model": m}
        for k in METRICS[task]:
            if k in g:
                mu, lo, hi = mean_ci(g[k].values)
                r[k] = mu
                r[f"{k}_sd"] = g[k].std(ddof=1)
                r[f"{k}_lo"], r[f"{k}_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows).sort_values(PRIMARY[task], ascending=False)


def cd_plot(avg_ranks: pd.Series, cd: float, title: str, folder, name):
    r = avg_ranks.sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 0.45 * len(r) + 1))
    ax.hlines(range(len(r)), 1, r.values, color="#c9d6df", lw=1)
    ax.scatter(r.values, range(len(r)), color="#2a6f97", zorder=3)
    best = r.iloc[0]
    ax.axvspan(best, best + cd, color="#e07a5f", alpha=0.15, label=f"Nemenyi CD = {cd:.2f}")
    ax.set_yticks(range(len(r)), [label(m) for m in r.index])
    ax.invert_yaxis()
    ax.set_xlabel("Average rank across outer splits (1 = best)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    save(fig, folder, name)


def analyse(cfg, variant, task):
    p = cfg.results / f"cv_{variant}_{task}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    summ = summarise(df, task)
    summ.to_csv(cfg.results / f"summary_{variant}_{task}.csv", index=False)
    prim = PRIMARY[task]
    wide = df.pivot(index="split", columns="model", values=prim).dropna(axis=1)
    out = {"variant": variant, "task": task, "primary_metric": prim, "n_splits": len(wide)}
    models = list(wide.columns)
    if len(models) >= 3:
        stat, pval = friedmanchisquare(*[wide[m] for m in models])
        out["friedman"] = {"chi2": stat, "p": pval}
        ranks = wide.rank(axis=1, ascending=False).mean()
        k, n = len(models), len(wide)
        q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}[min(k, 10)]
        cd = q * np.sqrt(k * (k + 1) / (6 * n))
        out["average_ranks"], out["nemenyi_cd"] = ranks.to_dict(), cd
        cd_plot(ranks, cd, f"{prim} — {variant}, {task}", cfg.figures, f"fig_cd_{variant}_{task}")
        try:
            import scikit_posthocs as sp

            sp.posthoc_nemenyi_friedman(wide.values).set_axis(models, axis=0).set_axis(models, axis=1) \
                .to_csv(cfg.results / f"nemenyi_{variant}_{task}.csv")
        except Exception as exc:
            log(f"nemenyi skipped: {exc}")
    best = wide.mean().idxmax()
    out["best_model"] = best
    n_tr, n_te = int(df["n_train"].iloc[0]), int(df["n_test"].iloc[0])
    pw = []
    for m in models:
        if m == best:
            continue
        pw.append({"vs": m, "mean_diff": float((wide[best] - wide[m]).mean()),
                   "p_corrected_ttest": corrected_resampled_ttest(wide[best] - wide[m], n_tr, n_te)})
    if pw:
        adj = multipletests([r["p_corrected_ttest"] for r in pw], method="holm")[1]
        for r, a in zip(pw, adj):
            r["p_holm"] = float(a)
    out["pairwise_vs_best"] = pw

    oof_p = cfg.results / f"oof_{variant}_{task}.csv.gz"
    if oof_p.exists():
        oof = pd.read_csv(oof_p)
        o0 = oof[oof.repeat == 0].sort_values(["model", "idx"])
        ref = o0[o0.model == best].set_index("idx")
        res = []
        for m in models:
            if m == best:
                continue
            other = o0[o0.model == m].set_index("idx").loc[ref.index]
            if task == "binary":
                a1, a2, pv = delong_test(ref["y"].values, ref["p1"].values, other["p1"].values)
                res.append({"best": best, "vs": m, "auc_best": a1, "auc_other": a2, "p_delong": pv})
            else:
                pc = [c for c in ref.columns if c.startswith("p") and c[1:].isdigit()]
                pv = mcnemar(ref["y"].values, ref[pc].values.argmax(1), other[pc].values.argmax(1))
                res.append({"best": best, "vs": m, "p_mcnemar": pv})
        if res:
            pd.DataFrame(res).to_csv(cfg.results / f"{'delong' if task == 'binary' else 'mcnemar'}_{variant}_{task}.csv",
                                     index=False)
    (cfg.results / f"stats_{variant}_{task}.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"{variant}/{task}: best={best}  Friedman p={out.get('friedman', {}).get('p', float('nan')):.3g}")
    return summ


def main(cfg):
    summaries = {}
    for v in cfg["variants"]:
        for t in ["multiclass", "binary"]:
            s = analyse(cfg, v, t)
            if s is not None:
                summaries[(v, t)] = s
    rows = []
    for t in ["multiclass", "binary"]:
        if ("full", t) in summaries and ("dedup", t) in summaries:
            f, d = summaries[("full", t)].set_index("model"), summaries[("dedup", t)].set_index("model")
            for m in d.index.intersection(f.index):
                for k in (["accuracy", "f1_macro", "auc_ovr_macro"] if t == "multiclass" else ["sensitivity", "auc", "average_precision"]):
                    rows.append({"task": t, "model": m, "metric": k, "with_duplicates": f.loc[m, k],
                                 "deduplicated": d.loc[m, k], "inflation": f.loc[m, k] - d.loc[m, k]})
    if rows:
        pd.DataFrame(rows).to_csv(cfg.results / "leakage_inflation.csv", index=False)
        log("leakage inflation table written (duplicates vs dedup)")


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
