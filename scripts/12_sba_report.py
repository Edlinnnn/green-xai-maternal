"""Step 12 - figures for the SBA report (conference set-up: 3-class, all 1,014 rows, XGBoost).

  python scripts/12_sba_report.py
  python scripts/12_sba_report.py --n-estimators 100 --max-depth 6 --learning-rate 0.3   # match your notebook

Re-creates the model used in the SBA report (Table 7.1): XGBoost, Low/Mid/High, stratified 80:20
split with seed 42 on the raw UCI file, no de-duplication. Then it produces:
  models/sba_xgb_multiclass.joblib            model + data used by app.py
  figures_sba/fig_shap_lime_consistency.png   Figure 7.13 (SHAP vs LIME agreement)
  figures_sba/fig_shap_local_fixed.png        corrected SHAP local explanations (Figure 7.4 area)
  results_sba/consistency_per_patient.csv     per-patient Spearman rho and top-3 Jaccard
and prints a summary block to paste back.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, recall_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from gxai.config import ROOT, base_parser, load_config, log  # noqa: E402
from gxai.data import load_uci_raw  # noqa: E402

CLASSES = ["low risk", "mid risk", "high risk"]


def shap_class(sv, k):
    """(n, f) SHAP values for class k, whatever shape the installed shap version returns."""
    if isinstance(sv, list):
        return np.asarray(sv[k])
    sv = np.asarray(sv)
    return sv[:, :, k] if sv.ndim == 3 else sv


def main(cfg, a):
    from xgboost import XGBClassifier

    feats, tgt = cfg["uci"]["features"], cfg["uci"]["target"]
    df = load_uci_raw(cfg)
    df["y"] = df[tgt].map(cfg["uci"]["label_map"]).astype(int)
    X, y = df[feats].astype(float), df["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=cfg["seed"])
    Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
    ytr, yte = ytr.reset_index(drop=True).values, yte.reset_index(drop=True).values

    model = XGBClassifier(n_estimators=a.n_estimators, max_depth=a.max_depth, learning_rate=a.learning_rate,
                          eval_metric="mlogloss", random_state=cfg["seed"], n_jobs=1, verbosity=0)
    model.fit(Xtr, ytr)
    pred = model.predict_proba(Xte).argmax(1)
    acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
    hr = recall_score(yte, pred, labels=[2], average=None)[0]
    log(f"rows={len(df)} train={len(Xtr)} test={len(Xte)}  accuracy={acc*100:.2f}%  macro-F1={f1:.4f}  "
        f"high-risk recall={hr*100:.1f}%   (report: 85.22% / 0.8561 / 96.4%)")

    mdir, fdir, rdir = cfg.models_path, ROOT / "figures_sba", ROOT / "results_sba"
    fdir.mkdir(exist_ok=True)
    rdir.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": feats, "classes": CLASSES, "X_train": Xtr, "y_train": ytr,
                 "test_accuracy": acc, "test_macro_f1": f1, "plausible_ranges": cfg["uci"]["plausible_ranges"]},
                mdir / "sba_xgb_multiclass.joblib")
    log(f"saved {mdir / 'sba_xgb_multiclass.joblib'}")

    # ------------------------------------------------------------ SHAP (predicted class of each patient)
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    sv = shap.TreeExplainer(model).shap_values(Xte)
    S = np.vstack([shap_class(sv, pred[i])[i] for i in range(len(Xte))])

    # ------------------------------------------------------------ LIME (same class, real units)
    def proba(A):
        return model.predict_proba(pd.DataFrame(A, columns=feats))

    lx = LimeTabularExplainer(Xtr.values, feature_names=feats, class_names=CLASSES, mode="classification",
                              discretize_continuous=True, random_state=cfg["seed"])
    W = np.zeros_like(S)
    for i in range(len(Xte)):
        e = lx.explain_instance(Xte.values[i], proba, labels=[pred[i]], num_features=len(feats),
                                num_samples=a.lime_samples)
        for fi, w in e.as_map()[pred[i]]:
            W[i, fi] = w
        if (i + 1) % 50 == 0:
            log(f"LIME {i + 1}/{len(Xte)}")

    rho, jac = [], []
    for s_, w_ in zip(np.abs(S), np.abs(W)):
        r = spearmanr(s_, w_).correlation
        rho.append(np.nan if np.isnan(r) else r)
        t1, t2 = set(np.argsort(-s_)[:3]), set(np.argsort(-w_)[:3])
        jac.append(len(t1 & t2) / len(t1 | t2))
    rho, jac = np.array(rho), np.array(jac)
    gS, gW = np.abs(S).mean(0), np.abs(W).mean(0)
    g_rho = spearmanr(gS, gW).correlation
    pd.DataFrame({"patient": range(len(Xte)), "actual": [CLASSES[v] for v in yte],
                  "predicted": [CLASSES[v] for v in pred], "spearman_rho": rho, "top3_jaccard": jac}
                 ).to_csv(rdir / "consistency_per_patient.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    xs, wd = np.arange(len(feats)), 0.38
    ax[0].bar(xs - wd / 2, gS / gS.max(), wd, label="SHAP", color="#e74c3c", edgecolor="k")
    ax[0].bar(xs + wd / 2, gW / gW.max(), wd, label="LIME", color="#3498db", edgecolor="k")
    ax[0].set_xticks(xs, feats, rotation=25)
    ax[0].set_ylabel("Normalised mean |attribution|")
    ax[0].legend()
    ax[0].set_title(f"(a) Global importance, rank ρ = {g_rho:.2f}", fontweight="bold")
    ax[1].hist(rho[~np.isnan(rho)], bins=np.linspace(-1, 1, 21), color="#2ecc71", edgecolor="k")
    ax[1].axvline(np.nanmean(rho), color="k", ls="--", label=f"mean = {np.nanmean(rho):.2f}")
    ax[1].axvline(0.5, color="#e74c3c", ls=":", label="low-agreement threshold (0.5)")
    ax[1].set(xlabel="Spearman ρ per patient", ylabel="Patients")
    ax[1].legend(fontsize=9)
    ax[1].set_title("(b) Rank agreement per patient", fontweight="bold")
    vals, cnts = np.unique(np.round(jac, 2), return_counts=True)
    ax[2].bar([f"{v:.2f}" for v in vals], cnts, color="#f39c12", edgecolor="k")
    ax[2].set(xlabel="Top-3 Jaccard similarity", ylabel="Patients")
    ax[2].set_title(f"(c) Top-3 overlap, mean J = {jac.mean():.2f}", fontweight="bold")
    fig.suptitle("SHAP vs LIME Consistency Analysis - XGBoost (test set, n = %d)" % len(Xte),
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(fdir / "fig_shap_lime_consistency.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------ corrected SHAP local explanations
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    cols = ["#27ae60", "#f39c12", "#e74c3c"]
    for k, axk in enumerate(axes):
        idx = np.where((yte == k) & (pred == k))[0]
        i = int(idx[0]) if len(idx) else int(np.where(pred == k)[0][0])
        v = shap_class(sv, k)[i]
        o = np.argsort(np.abs(v))
        axk.barh([f"{feats[j]} = {round(Xte.iloc[i, j], 2):g}" for j in o], v[o],
                 color=["#e74c3c" if t > 0 else "#3498db" for t in v[o]], edgecolor="k")
        axk.axvline(0, color="k", lw=0.8)
        axk.set_xlabel(f'SHAP value toward "{CLASSES[k]}"')
        axk.set_title(f"Test patient #{i} | Actual: {CLASSES[yte[i]].upper()} | Predicted: {CLASSES[k].upper()}\n"
                      f"P({CLASSES[k]}) = {model.predict_proba(Xte.iloc[[i]])[0, k]:.2f}",
                      color=cols[k], fontweight="bold", fontsize=11)
    fig.text(0.5, -0.02, "Red = pushes toward the predicted class, Blue = pushes away from it",
             ha="center", fontsize=11)
    fig.suptitle("SHAP Local Explanations - Sample Patients (XGBoost)", fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(fdir / "fig_shap_local_fixed.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n========== COPY THIS BLOCK TO CLAUDE ==========")
    print(f"Model                       : XGBoost (n_estimators={a.n_estimators}, max_depth={a.max_depth}, "
          f"learning_rate={a.learning_rate})")
    print(f"Rows / test patients        : {len(df)} / {len(Xte)}")
    print(f"Test accuracy / macro-F1    : {acc*100:.2f}% / {f1:.4f}   high-risk recall: {hr*100:.1f}%")
    print(f"Mean Spearman rho           : {np.nanmean(rho):.3f} (sd {np.nanstd(rho):.3f})")
    print(f"Mean top-3 Jaccard          : {jac.mean():.3f} (sd {jac.std():.3f})")
    print(f"% patients with rho < 0.5   : {np.nanmean(rho < 0.5) * 100:.1f}%")
    print(f"Global rank rho (SHAP/LIME) : {g_rho:.3f}")
    print("SHAP global order           :", [feats[i] for i in np.argsort(-gS)])
    print("LIME global order           :", [feats[i] for i in np.argsort(-gW)])
    print("================================================")
    log(f"figures saved in {fdir}")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.3)
    ap.add_argument("--lime-samples", type=int, default=5000)
    a = ap.parse_args()
    main(load_config(a.config, a.fast), a)