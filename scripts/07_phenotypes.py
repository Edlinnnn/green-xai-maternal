"""Step 07 — Task B: hypertensive vs glycemic drivers of High-risk predictions.

  python scripts/07_phenotypes.py
Uses OUT-OF-FOLD SHAP (every woman explained by a model that never saw her) for the selected binary model.
Clinical thresholds are used ONLY to interpret phenotypes, never as labels.
Outputs:
  results/phenotypes.csv                one row per woman: SHAP shares, rule phenotype, k-means cluster, flags
  results/phenotype_summary.csv         size + median vitals + flag rates per phenotype
  results/phenotype_stats.json          chi-square phenotype x clinical flags, ARI(rule, k-means), silhouette
  results/shap_interactions.csv         mean |interaction| matrix (tree models)
  figures/fig_phenotype_ternary, fig_phenotype_profiles, fig_shap_dependence_BS_SBP, fig_shap_interaction_heatmap
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.cv import _pipe  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.explain import shap_values  # noqa: E402
from gxai.models import TREE_MODELS  # noqa: E402
from gxai.plots import label, save  # noqa: E402

PHENO_COLORS = {"glycemic-driven": "#d4a017", "hypertensive-driven": "#c44536", "mixed": "#8d6cab",
                "other-driven": "#5c6b73"}


def oof_shap(cfg, sel, params, X, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=cfg["seed"])
    S = np.zeros(X.shape)
    I = np.zeros((len(X), X.shape[1], X.shape[1])) if sel in TREE_MODELS else None
    P = np.zeros(len(X))
    for tr, te in skf.split(X, y):
        pipe = _pipe(cfg, sel, params, 2, y.iloc[tr]).fit(X.iloc[tr], y.iloc[tr])
        sv, iv = shap_values(pipe, sel, X.iloc[tr], X.iloc[te], 1, interactions=I is not None)
        S[te] = sv
        if I is not None and iv is not None:
            I[te] = iv
        P[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return S, I, P


def main(cfg):
    ph = cfg["phenotypes"]
    sel = json.loads((cfg.results / "selected_model.json").read_text())["model"]
    bundle = joblib.load(cfg.models_path / f"binary_{sel}.joblib")
    df = load_processed(cfg, "dedup")
    X, y = xy(cfg, df, "binary")
    feats = list(X.columns)
    S, I, P = oof_shap(cfg, sel, bundle["params"], X, y)
    np.save(cfg.results / "shap_oof_binary_selected.npy", S)

    pos = np.clip(S, 0, None)
    gi = [feats.index(f) for f in ph["glycemic_features"]]
    hi = [feats.index(f) for f in ph["hypertensive_features"]]
    glyc, hyp, total = pos[:, gi].sum(1), pos[:, hi].sum(1), pos.sum(1) + 1e-12
    vital_share = (glyc + hyp) / total
    glyc_share = glyc / (glyc + hyp + 1e-12)
    d = ph["dominance_threshold"]
    rule = np.where(vital_share < ph["min_vital_share"], "other-driven",
                    np.where(glyc_share >= d, "glycemic-driven", np.where(glyc_share <= 1 - d, "hypertensive-driven", "mixed")))
    f = ph["clinical_flags"]
    out = df[feats].copy()
    out["y_high"], out["p_high_oof"] = y.values, P
    out["glycemic_share"], out["hypertensive_share"] = glyc / total, hyp / total
    out["other_share"] = 1 - out.glycemic_share - out.hypertensive_share
    out["phenotype"] = rule
    out["flag_hypertension"] = ((df.SystolicBP >= f["hypertension_sbp"]) | (df.DiastolicBP >= f["hypertension_dbp"])).astype(int)
    out["flag_hyperglycemia"] = (df.BS >= f["hyperglycemia_bs_mmol"]).astype(int)

    H = out[out.y_high == 1].copy()          # phenotype the clinically High-risk women
    Sh = S[out.y_high.values == 1]
    best_k, best_sil, km_lab = None, -1, None
    for k in range(ph["kmeans_k_range"][0], ph["kmeans_k_range"][1] + 1):
        if k >= len(H):
            break
        lab = KMeans(k, n_init=20, random_state=cfg["seed"]).fit_predict(Sh)
        s = silhouette_score(Sh, lab)
        if s > best_sil:
            best_k, best_sil, km_lab = k, s, lab
    H["kmeans_cluster"] = km_lab
    out = out.join(H[["kmeans_cluster"]])
    out.to_csv(cfg.results / "phenotypes.csv", index=False)

    summ = H.groupby("phenotype").agg(n=("phenotype", "size"), **{f"median_{c}": (c, "median") for c in feats},
                                      pct_flag_hypertension=("flag_hypertension", lambda s: 100 * s.mean()),
                                      pct_flag_hyperglycemia=("flag_hyperglycemia", lambda s: 100 * s.mean()),
                                      mean_p_high=("p_high_oof", "mean"))
    summ["pct_of_high_risk"] = 100 * summ.n / summ.n.sum()
    summ.to_csv(cfg.results / "phenotype_summary.csv")
    stats = {"selected_model": sel, "n_high_risk": int(len(H)), "kmeans_best_k": best_k, "kmeans_silhouette": best_sil,
             "ARI_rule_vs_kmeans": adjusted_rand_score(H.phenotype, H.kmeans_cluster)}
    for flag in ["flag_hypertension", "flag_hyperglycemia"]:
        ct = pd.crosstab(H.phenotype, H[flag])
        if ct.shape[0] > 1 and ct.shape[1] > 1:
            chi2, p, dof, _ = chi2_contingency(ct)
            stats[f"chi2_phenotype_x_{flag}"] = {"chi2": chi2, "p": p, "dof": dof, "table": ct.to_dict()}
    (cfg.results / "phenotype_stats.json").write_text(json.dumps(stats, indent=2, default=float))
    log(f"phenotypes among {len(H)} High-risk women:\n{summ[['n', 'pct_of_high_risk', 'pct_flag_hypertension', 'pct_flag_hyperglycemia']].round(1).to_string()}")
    log(f"k-means best k={best_k} (silhouette {best_sil:.2f}); ARI vs rule phenotypes = {stats['ARI_rule_vs_kmeans']:.2f}")

    # --- figures
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for name, g in H.groupby("phenotype"):
        ax.scatter(g.hypertensive_share, g.glycemic_share, s=18, alpha=0.8, color=PHENO_COLORS.get(name, "#333"),
                   label=f"{name} (n={len(g)})")
    ax.plot([0, 1], [1, 0], ":", color="#999")
    ax.set(xlabel="Hypertensive share of positive SHAP (SBP+DBP)", ylabel="Glycemic share of positive SHAP (BS)",
           xlim=(0, 1), ylim=(0, 1), title=f"Drivers of High-risk predictions — {label(sel)}")
    ax.legend(fontsize=6)
    save(fig, cfg.figures, "fig_phenotype_ternary")

    prof = H.groupby("phenotype")[feats].median()
    z = (prof - df[feats].median()) / df[feats].std()
    fig, ax = plt.subplots(figsize=(5, 0.5 * len(z) + 1.4))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(feats)), feats, rotation=30, ha="right")
    ax.set_yticks(range(len(z)), z.index)
    fig.colorbar(im, ax=ax, label="median vs cohort (SD units)")
    ax.set_title("Vital-sign profile of each phenotype")
    save(fig, cfg.figures, "fig_phenotype_profiles")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3))
    for ax, feat, other in [(axes[0], "BS", "SystolicBP"), (axes[1], "SystolicBP", "BS")]:
        j = feats.index(feat)
        sc = ax.scatter(X[feat], S[:, j], c=X[other], cmap="viridis", s=10)
        ax.axhline(0, color="#999", lw=0.8)
        ax.set(xlabel=feat, ylabel=f"SHAP({feat})", title=f"Dependence of {feat} (colour = {other})")
        fig.colorbar(sc, ax=ax)
    save(fig, cfg.figures, "fig_shap_dependence_BS_SBP")

    if I is not None and np.abs(I).sum() > 0:
        M = pd.DataFrame(np.abs(I).mean(0), index=feats, columns=feats)
        M.to_csv(cfg.results / "shap_interactions.csv")
        off = M.where(~np.eye(len(feats), dtype=bool))
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        im = ax.imshow(off.values, cmap="Purples")
        ax.set_xticks(range(len(feats)), feats, rotation=40, ha="right")
        ax.set_yticks(range(len(feats)), feats)
        fig.colorbar(im, ax=ax, label="mean |SHAP interaction|")
        ax.set_title("Pairwise SHAP interactions (off-diagonal)")
        save(fig, cfg.figures, "fig_shap_interaction_heatmap")
        log(f"strongest interaction pair: {off.stack().idxmax()}")


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
