"""
make_journal_figures.py  --  Figs 3, 4 and 5 for the Health Information Science and Systems paper.

Reads the result files your pipeline already wrote and redraws them to the journal's rules:
  * width 84 mm (one column) or 174 mm (full width), as the journal's artwork guidelines require;
    all lettering Arial/Helvetica 8 pt at that final size (guideline: 8-12 pt), fonts embedded
  * no title inside the figure (the caption is in main.tex)
  * readable in black and white (markers and line styles, not colour)

Usage (from the project root, i.e. the folder that contains results/):
    python make_journal_figures.py
Outputs:
    figures_journal/Fig3.pdf   critical-difference diagram, binary AUC, de-duplicated data
    figures_journal/Fig4.pdf   ROC and precision-recall curves on the hold-out set, binary task (174 mm)
    figures_journal/Fig5.pdf   lifecycle performance-carbon Pareto front, binary task
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")
OUT = Path("figures_journal")
OUT.mkdir(exist_ok=True)

MM = 1 / 25.4                      # inches per millimetre
WIDTH = 84 * MM                    # one-column figure width (journal artwork guidelines)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "mathtext.default": "regular",   # subscripts in Arial, not DejaVu
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts
    "savefig.dpi": 600,
    "figure.constrained_layout.use": True,          # keep the exact 84 mm width
})

NAMES = {"lr": "Logistic regression", "svm": "SVM", "dt": "Decision tree", "rf": "Random Forest",
         "xgb": "XGBoost", "lgbm": "LightGBM", "cat": "CatBoost", "ebm": "EBM", "mlp": "MLP"}
# label position for each model in Fig. 5: (x offset, y offset in points, horizontal alignment)
LABEL_POS = {"xgb": (-6, 3, "right"), "cat": (6, -6, "left"), "lgbm": (0, 8, "center"), "ebm": (0, 8, "center"),
             "rf": (5, -9, "right"), "dt": (0, -9, "center"), "svm": (0, 7, "center"),
             "lr": (0, 7, "center"), "mlp": (6, -1, "left")}
MARKERS = {"lr": "v", "svm": "<", "dt": ">", "rf": "s", "xgb": "o", "lgbm": "D", "cat": "^", "ebm": "P", "mlp": "X"}
Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def name(m):
    return NAMES.get(m, m)


# ---------------------------------------------------------------- Fig. 3
def fig3_cd():
    cv = pd.read_csv(RESULTS / "cv_dedup_binary.csv")
    wide = cv.pivot(index="split", columns="model", values="auc").dropna(axis=1)
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    k, n = wide.shape[1], wide.shape[0]
    cd = Q_ALPHA[min(k, 10)] * np.sqrt(k * (k + 1) / (6 * n))

    fig, ax = plt.subplots(figsize=(WIDTH, (0.22 * k + 0.6)))
    y = np.arange(k)
    best = ranks.iloc[0]
    ax.axvspan(best, best + cd, color="0.85", lw=0, zorder=0)
    ax.hlines(y, 1, ranks.values, color="0.6", lw=0.6, zorder=1)
    ax.scatter(ranks.values, y, s=16, color="black", zorder=3)
    for yi, (m, r) in zip(y, ranks.items()):
        ax.annotate(f"{r:.2f}", (r, yi), xytext=(4, -1), textcoords="offset points", fontsize=8, va="center")
    ax.set_yticks(y, [name(m) for m in ranks.index])
    ax.invert_yaxis()
    ax.set_xlim(1, k + 0.6)
    ax.set_xticks(range(1, k + 1))
    ax.set_xlabel("Average rank of AUC (1 = best)")
    ax.text(best + cd / 2, -0.9, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(k - 0.5, -1.2)
    fig.savefig(OUT / "Fig3.pdf")
    fig.savefig(OUT / "Fig3.png")
    plt.close(fig)
    print(f"Fig3: k={k} models, n={n} folds, CD={cd:.2f}")
    print(ranks.round(2).to_string())


# ---------------------------------------------------------------- Fig. 4
FULL = 174 * MM                    # full-width figure (journal artwork guidelines)
# line style per model: ensembles solid, other models dashed/dotted; grey levels + styles keep it readable in B/W
CURVE = {"xgb": ("black", "-", 1.4), "lgbm": ("#555555", "-", 0.9), "ebm": ("#999999", "-", 0.9),
         "rf": ("black", (0, (5, 1.5)), 0.8), "cat": ("#777777", (0, (5, 1.5)), 0.8),
         "dt": ("black", (0, (1, 1.2)), 0.9), "svm": ("#777777", (0, (1, 1.2)), 0.9),
         "lr": ("black", (0, (6, 1.5, 1, 1.5)), 0.8), "mlp": ("#777777", (0, (6, 1.5, 1, 1.5)), 0.8)}
ORDER = ["xgb", "lgbm", "ebm", "rf", "cat", "dt", "svm", "lr", "mlp"]


def fig4_roc_pr():
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    d = pd.read_csv(RESULTS / "holdout_preds_binary.csv")
    y = d["y"].to_numpy()
    models = [m for m in ORDER if f"{m}_p1" in d.columns] + \
             [c[:-3] for c in d.columns if c.endswith("_p1") and c[:-3] not in ORDER]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 82 * MM))
    rows, handles = [], []
    for m in models:
        p = d[f"{m}_p1"].to_numpy()
        col, ls, lw = CURVE.get(m, ("black", "-", 0.8))
        auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        rows.append((name(m), auc, ap))
        fpr, tpr, _ = roc_curve(y, p)
        h, = a1.plot(fpr, tpr, color=col, ls=ls, lw=lw, drawstyle="steps-post",
                     label=f"{name(m)} ({auc:.2f}, {ap:.2f})")
        handles.append(h)
        pr, rc, _ = precision_recall_curve(y, p)
        a2.step(rc, pr, where="post", color=col, ls=ls, lw=lw)
    a1.plot([0, 1], [0, 1], ":", color="#AAAAAA", lw=0.7)
    prev = y.mean()
    a2.axhline(prev, ls=":", color="#AAAAAA", lw=0.7)
    a2.annotate(f"Prevalence {prev:.2f}", (0.5, prev), xytext=(0, -3), textcoords="offset points",
                fontsize=8, color="#666666", va="top", ha="center")
    for ax, xl, yl, tag in ((a1, "1 \u2212 specificity", "Sensitivity", "a"),
                            (a2, "Recall (sensitivity)", "Precision (PPV)", "b")):
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(0 if ax is a2 else -0.01, 1.02)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.text(-0.12, 1.02, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, handlelength=2.6,
               columnspacing=2.0, labelspacing=0.3, title="Model (AUC, AP)", title_fontsize=8)
    fig.savefig(OUT / "Fig4.pdf")
    fig.savefig(OUT / "Fig4.png")
    plt.close(fig)
    print(f"Fig4: hold-out n={len(y)}, high-risk={int(y.sum())}")
    for nm, auc, ap in sorted(rows, key=lambda r: -r[1]):
        print(f"   {nm:20s} AUC {auc:.3f}   AP {ap:.3f}")


# ---------------------------------------------------------------- Fig. 5
def fig5_pareto():
    g = pd.read_csv(RESULTS / "green_dedup_binary.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(WIDTH, 62 * MM))
    for m, r in g.iterrows():
        on_front = bool(r.pareto_lifecycle)
        ax.scatter(r.co2_lifecycle_g, r.perf, marker=MARKERS.get(m, "o"), s=26,
                   facecolor="black" if on_front else "white", edgecolor="black", linewidth=0.7, zorder=3)
        dx, dy, ha = LABEL_POS.get(m, (4, 2, "left"))
        ax.annotate(name(m), (r.co2_lifecycle_g, r.perf), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, ha=ha, va="center")
    fr = g[g.pareto_lifecycle.astype(bool)].sort_values("co2_lifecycle_g")
    ax.plot(fr.co2_lifecycle_g, fr.perf, "--", color="black", lw=0.8, zorder=2, label="Pareto front")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = g.co2_lifecycle_g.min(), g.co2_lifecycle_g.max()
    ticks = [t for t in [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100] if lo / 1.5 <= t <= hi * 1.5]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(lo / 1.4, hi * 1.6)
    ax.margins(y=0.08)
    ax.set_xlabel("Lifecycle emissions (g CO$_2$e, log scale)")
    ax.set_ylabel("Average precision")
    ax.legend(loc="center right")
    fig.savefig(OUT / "Fig5.pdf")
    fig.savefig(OUT / "Fig5.png")
    plt.close(fig)
    print("Fig5: Pareto models =", [name(m) for m in fr.index])


if __name__ == "__main__":
    fig3_cd()
    fig4_roc_pr()
    fig5_pareto()
    print(f"Saved to {OUT.resolve()}")