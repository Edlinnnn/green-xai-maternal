"""Step 05 — final models on a stratified hold-out split (for XAI, plots, deployment).

  python scripts/05_holdout_final.py
The split is made on the DE-DUPLICATED data. Each model is tuned with inner CV on the training part only.
Outputs:
  models/<task>_<model>.joblib                 fitted pipeline + threshold + params
  results/holdout_split.csv                    which row went to train/test
  results/holdout_metrics_<task>.csv           test metrics (+ bootstrap 95% CI for binary AUC/sensitivity)
  results/holdout_preds_<task>.csv             test probabilities
  results/selected_model.json                  model carried into steps 06-10
  figures/fig_confusion_multiclass, fig_roc_pr_binary, fig_calibration_binary, fig_dca_binary
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.cv import fit_tuned  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.metrics import binary_metrics, bootstrap_ci, multiclass_metrics, net_benefit, net_benefit_treat_all  # noqa: E402
from gxai.models import available  # noqa: E402
from gxai.plots import color, label, save  # noqa: E402


def choose_model(cfg, models):
    if cfg["selected_model"] != "auto":
        return cfg["selected_model"], "set in config"
    p = cfg.results / "cv_dedup_binary.csv"
    if p.exists():
        cv = pd.read_csv(p)
        s = cv[cv.model.isin(models)].groupby("model")["auc"].mean()
        return s.idxmax(), f"highest mean nested-CV AUC on the binary task ({s.max():.3f})"
    return "rf", "fallback (step 02 not run)"


def split(cfg):
    df = load_processed(cfg, "dedup")
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=cfg["cv"]["holdout_size"], stratify=df["y3"], random_state=cfg["seed"])
    pd.DataFrame({"idx": idx, "set": np.where(np.isin(idx, te), "test", "train")}).to_csv(
        cfg.results / "holdout_split.csv", index=False)
    return df, tr, te


def main(cfg, models):
    df, tr, te = split(cfg)
    for task in ["multiclass", "binary"]:
        X, y = xy(cfg, df, task)
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        mets, preds = [], {"idx": te, "y": yte.values}
        for m in models:
            log(f"holdout {task}: tuning {m}")
            pipe, params, thr, _ = fit_tuned(cfg, m, Xtr, ytr, task)
            joblib.dump({"pipe": pipe, "threshold": thr, "params": params, "features": list(X.columns), "task": task},
                        cfg.models_path / f"{task}_{m}.joblib")
            proba = pipe.predict_proba(Xte)
            if task == "multiclass":
                r = multiclass_metrics(yte.values, proba)
                for k in range(3):
                    preds[f"{m}_p{k}"] = proba[:, k]
            else:
                r = binary_metrics(yte.values, proba[:, 1], thr)
                for key, fn in [("auc", roc_auc_score),
                                ("sensitivity", lambda a, b, t=thr: ((b >= t) & (a == 1)).sum() / max(1, (a == 1).sum()))]:
                    _, lo, hi = bootstrap_ci(fn, yte.values, proba[:, 1], n=cfg["fairness"]["bootstrap"], seed=cfg["seed"])
                    r[f"{key}_lo"], r[f"{key}_hi"] = lo, hi
                preds[f"{m}_p1"] = proba[:, 1]
                preds[f"{m}_thr"] = thr
            mets.append({"model": m, **r, "params": str(params)})
        pd.DataFrame(mets).to_csv(cfg.results / f"holdout_metrics_{task}.csv", index=False)
        P = pd.DataFrame(preds)
        P.to_csv(cfg.results / f"holdout_preds_{task}.csv", index=False)
        figures(cfg, task, P, models)

    sel, why = choose_model(cfg, models)
    (cfg.results / "selected_model.json").write_text(json.dumps({"model": sel, "reason": why}, indent=2))
    log(f"selected model for XAI/phenotyping/deployment: {sel} ({why})")


def figures(cfg, task, P, models):
    y = P["y"].values
    if task == "multiclass":
        n = len(models)
        cols = min(4, n)
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(2.6 * cols, 2.5 * np.ceil(n / cols)))
        for ax, m in zip(np.atleast_1d(axes).ravel(), models):
            pred = P[[f"{m}_p{k}" for k in range(3)]].values.argmax(1)
            ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Low", "Mid", "High"], ax=ax,
                                                    colorbar=False, cmap="Blues")
            ax.set_title(label(m), fontsize=8)
        for ax in np.atleast_1d(axes).ravel()[n:]:
            ax.axis("off")
        save(fig, cfg.figures, "fig_confusion_multiclass")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for m in models:
        p = P[f"{m}_p1"].values
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=color(m), lw=1.3, label=f"{label(m)} ({roc_auc_score(y, p):.2f})")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=color(m), lw=1.3)
    a1.plot([0, 1], [0, 1], ":", color="#999")
    a1.set(xlabel="1 − specificity", ylabel="Sensitivity", title="ROC — High-risk vs not")
    a1.legend(fontsize=6)
    a2.axhline(y.mean(), ls=":", color="#999")
    a2.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision–recall")
    save(fig, cfg.figures, "fig_roc_pr_binary")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    for m in models:
        fp, mp = calibration_curve(y, P[f"{m}_p1"].values, n_bins=8, strategy="quantile")
        ax.plot(mp, fp, "o-", ms=3, color=color(m), label=label(m), lw=1)
    ax.plot([0, 1], [0, 1], ":", color="#999")
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Calibration (hold-out)")
    ax.legend(fontsize=6)
    save(fig, cfg.figures, "fig_calibration_binary")

    th = np.linspace(0.01, 0.8, 80)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for m in models:
        ax.plot(th, net_benefit(y, P[f"{m}_p1"].values, th), color=color(m), lw=1.2, label=label(m))
    ax.plot(th, net_benefit_treat_all(y, th), "--", color="#777", label="Refer all")
    ax.axhline(0, color="#333", lw=0.8, label="Refer none")
    ax.set_ylim(-0.05, y.mean() + 0.05)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curve — High-risk referral")
    ax.legend(fontsize=6)
    save(fig, cfg.figures, "fig_dca_binary")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.fast)
    main(cfg, available(a.models or cfg["models"]))
