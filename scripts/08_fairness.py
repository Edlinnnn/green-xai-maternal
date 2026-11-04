"""Step 08 — fairness audit across maternal age groups (Fairlearn).

  python scripts/08_fairness.py
Uses the nested-CV out-of-fold predictions (dedup, binary) of EVERY model so the audit is not
limited to one split. Age is the only demographic attribute in the dataset — say so as a limitation.
Outputs:
  results/fairness_by_group.csv      per model x repeat x age group: sensitivity, specificity, PPV, selection rate, n
  results/fairness_summary.csv       per model: equalized-odds diff, demographic-parity diff, worst-group sensitivity
  results/fairness_bootstrap.csv     selected model: bootstrap 95% CI of sensitivity per age group
  figures/fig_fairness_sensitivity
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fairlearn.metrics import (MetricFrame, demographic_parity_difference, equalized_odds_difference,  # noqa: E402
                               selection_rate)
from sklearn.metrics import precision_score, recall_score  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.data import load_processed  # noqa: E402
from gxai.plots import color, label, save  # noqa: E402


def specificity(y, p):
    return recall_score(1 - np.asarray(y), 1 - np.asarray(p), zero_division=0)


def main(cfg):
    fa = cfg["fairness"]
    df = load_processed(cfg, "dedup")
    groups = pd.cut(df["Age"], bins=fa["age_bins"], labels=fa["age_labels"]).astype(str)
    oof = pd.read_csv(cfg.results / "oof_dedup_binary.csv.gz")
    oof["group"] = groups.values[oof["idx"].values]
    oof["pred"] = (oof["p1"] >= oof["threshold"]).astype(int)
    rows, summ = [], []
    for (m, r), g in oof.groupby(["model", "repeat"]):
        mf = MetricFrame(metrics={"sensitivity": lambda a, b: recall_score(a, b, zero_division=0),
                                  "specificity": specificity,
                                  "ppv": lambda a, b: precision_score(a, b, zero_division=0),
                                  "selection_rate": selection_rate,
                                  "n": lambda a, b: len(a), "n_high": lambda a, b: int(np.sum(a))},
                         y_true=g.y, y_pred=g.pred, sensitive_features=g.group)
        t = mf.by_group.reset_index().rename(columns={"sensitive_feature_0": "group"})
        t["model"], t["repeat"] = m, r
        rows.append(t)
        summ.append({"model": m, "repeat": r,
                     "equalized_odds_diff": equalized_odds_difference(g.y, g.pred, sensitive_features=g.group),
                     "demographic_parity_diff": demographic_parity_difference(g.y, g.pred, sensitive_features=g.group),
                     "worst_group_sensitivity": mf.by_group["sensitivity"][mf.by_group["n_high"] > 0].min()})
    B = pd.concat(rows, ignore_index=True)
    B.to_csv(cfg.results / "fairness_by_group.csv", index=False)
    S = pd.DataFrame(summ).groupby("model").agg(["mean", "std"])
    S.columns = ["_".join(c) for c in S.columns]
    S.drop(columns=[c for c in S.columns if c.startswith("repeat")]).to_csv(cfg.results / "fairness_summary.csv")
    log(f"fairness summary (mean over repeats):\n{S.filter(like='_mean').round(3).to_string()}")

    sel_p = cfg.results / "selected_model.json"
    sel = json.loads(sel_p.read_text())["model"] if sel_p.exists() else oof.model.iloc[0]
    g0 = oof[(oof.model == sel) & (oof.repeat == 0)]
    rng = np.random.default_rng(cfg["seed"])
    boot = []
    for grp, g in g0.groupby("group"):
        pos = g[g.y == 1]
        if len(pos) == 0:
            continue
        vals = [pos.pred.values[rng.integers(0, len(pos), len(pos))].mean() for _ in range(fa["bootstrap"])]
        boot.append({"group": grp, "n": len(g), "n_high": len(pos), "sensitivity": pos.pred.mean(),
                     "lo": np.percentile(vals, 2.5), "hi": np.percentile(vals, 97.5)})
    pd.DataFrame(boot).to_csv(cfg.results / "fairness_bootstrap.csv", index=False)

    agg = B.groupby(["model", "group"])["sensitivity"].mean().unstack()
    order = [g for g in fa["age_labels"] if g in agg.columns]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    w = 0.8 / len(agg)
    for i, m in enumerate(agg.index):
        ax.bar(np.arange(len(order)) + i * w, agg.loc[m, order], w, color=color(m), label=label(m))
    ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2, order)
    ax.set(ylabel="High-risk sensitivity", ylim=(0, 1.05), xlabel="Maternal age group",
           title="Sensitivity parity across age groups")
    ax.legend(fontsize=6, ncol=3)
    save(fig, cfg.figures, "fig_fairness_sensitivity")


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
