"""Step 06 — explainability: SHAP for every model, SHAP-LIME agreement & stability, DiCE counterfactuals.

  python scripts/06_explain.py
Needs step 05. Outputs:
  results/shap_global_<task>.csv          mean |SHAP| per model x feature (+ normalised)
  results/shap_concordance.json           Kendall's W of feature rankings across models
  results/shap_lime_agreement.csv         per model: Spearman (global), mean top-3 Jaccard (local)
  results/lime_stability.csv              selected model: top-3 Jaccard across LIME seeds
  results/dice_counterfactuals.csv        counterfactuals for High-risk test women (selected model)
  results/dice_summary.csv                how often / how much each vital had to change
  figures/fig_shap_heatmap_*, fig_shap_beeswarm_selected, fig_shap_lime_agreement
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.explain import kendalls_w, lime_weights, shap_values, topk_jaccard  # noqa: E402
from gxai.plots import label, save  # noqa: E402


def load_split(cfg, task):
    df = load_processed(cfg, "dedup")
    X, y = xy(cfg, df, task)
    s = pd.read_csv(cfg.results / "holdout_split.csv")
    tr, te = s.idx[s.set == "train"].values, s.idx[s.set == "test"].values
    return X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]


def loaded_models(cfg, task):
    out = {}
    for p in sorted(cfg.models_path.glob(f"{task}_*.joblib")):
        out[p.stem.split("_", 1)[1]] = joblib.load(p)
    return out


def main(cfg, lime_seeds, dice_n):
    sel = json.loads((cfg.results / "selected_model.json").read_text())["model"]
    feats = cfg["uci"]["features"]
    concord = {}
    for task, cls in [("binary", 1), ("multiclass", 2)]:
        Xtr, ytr, Xte, yte = load_split(cfg, task)
        bundles = loaded_models(cfg, task)
        glob, raw_store = {}, {}
        for m, b in bundles.items():
            sv, _ = shap_values(b["pipe"], m, Xtr, Xte, cls)
            raw_store[m] = sv
            glob[m] = np.abs(sv).mean(0)
            np.save(cfg.results / f"shap_test_{task}_{m}.npy", sv)
            log(f"SHAP {task}: {m} done")
        G = pd.DataFrame(glob, index=feats).T
        Gn = G.div(G.sum(1), axis=0)
        pd.concat([G.add_prefix("abs_"), Gn.add_prefix("norm_")], axis=1).to_csv(cfg.results / f"shap_global_{task}.csv")
        ranks = G.rank(axis=1, ascending=False).values
        concord[task] = {"kendalls_W": kendalls_w(ranks), "n_models": len(G),
                         "top_feature_per_model": G.idxmax(1).to_dict()}

        fig, ax = plt.subplots(figsize=(5.4, 0.35 * len(Gn) + 1.2))
        im = ax.imshow(Gn.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(feats)), feats, rotation=30, ha="right")
        ax.set_yticks(range(len(Gn)), [label(m) for m in Gn.index])
        for i in range(Gn.shape[0]):
            for j in range(Gn.shape[1]):
                ax.text(j, i, f"{Gn.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if Gn.values[i, j] > 0.35 else "black")
        fig.colorbar(im, ax=ax, label="share of mean |SHAP|")
        ax.set_title(f"Feature attribution across models ({'High vs not' if task == 'binary' else 'High class'}); "
                     f"Kendall's W={concord[task]['kendalls_W']:.2f}", fontsize=8)
        save(fig, cfg.figures, f"fig_shap_heatmap_{task}")

        if task != "binary":
            continue
        # beeswarm for the selected model
        import shap

        if sel in raw_store:
            plt.figure(figsize=(5, 3.2))
            shap.summary_plot(raw_store[sel], Xte, show=False, plot_size=None)
            plt.title(f"SHAP — {label(sel)} (High-risk probability)", fontsize=9)
            save(plt.gcf(), cfg.figures, "fig_shap_beeswarm_selected")

        # SHAP vs LIME agreement for every model
        agree = []
        for m, b in bundles.items():
            W = lime_weights(b["pipe"], Xtr, Xte, 1, seed=cfg["seed"])
            gl = np.abs(W).mean(0)
            rho = spearmanr(glob[m], gl)[0]
            jac = topk_jaccard(raw_store[m], W, k=3)
            agree.append({"model": m, "spearman_global": rho, "top3_jaccard_mean": jac.mean(),
                          "top3_jaccard_sd": jac.std(), "top1_match_rate": float(np.mean(
                              np.abs(raw_store[m]).argmax(1) == np.abs(W).argmax(1)))})
            if m == sel:
                np.save(cfg.results / "lime_test_binary_selected.npy", W)
            log(f"LIME agreement: {m} rho={rho:.2f} jaccard={jac.mean():.2f}")
        A = pd.DataFrame(agree)
        A.to_csv(cfg.results / "shap_lime_agreement.csv", index=False)
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        ax.barh([label(m) for m in A.model], A.top3_jaccard_mean, xerr=A.top3_jaccard_sd, color="#2a6f97")
        ax.set_xlim(0, 1)
        ax.set_xlabel("SHAP–LIME top-3 feature overlap (Jaccard)")
        ax.set_title("Local explanation agreement (test set)")
        save(fig, cfg.figures, "fig_shap_lime_agreement")

        # LIME stability (selected model)
        Ws = [lime_weights(bundles[sel]["pipe"], Xtr, Xte, 1, seed=s) for s in range(lime_seeds)]
        stab = [topk_jaccard(Ws[i], Ws[j]).mean() for i in range(len(Ws)) for j in range(i + 1, len(Ws))]
        pd.DataFrame({"pair": range(len(stab)), "top3_jaccard": stab}).to_csv(cfg.results / "lime_stability.csv", index=False)
        log(f"LIME stability ({sel}, {lime_seeds} seeds): mean top-3 Jaccard = {np.mean(stab):.2f}")

        dice(cfg, bundles[sel], sel, Xtr, ytr, Xte, yte, dice_n)
    (cfg.results / "shap_concordance.json").write_text(json.dumps(concord, indent=2, default=float))


def dice(cfg, bundle, sel, Xtr, ytr, Xte, yte, n_query):
    import dice_ml

    feats = list(Xtr.columns)
    pipe, thr = bundle["pipe"], bundle["threshold"]
    p = pipe.predict_proba(Xte)[:, 1]
    q = Xte[(p >= max(thr, 0.5)) & (yte.values == 1)].head(n_query)
    if q.empty:
        log("DiCE: no correctly-flagged High-risk test cases — skipped")
        return
    d = Xtr.copy()
    d["y"] = ytr.values
    vary = [f for f in feats if f != "Age"]
    rng = {f: [float(max(lo, Xtr[f].min())), float(min(hi, Xtr[f].max()))]
           for f, (lo, hi) in cfg["uci"]["plausible_ranges"].items() if f in vary}
    data = dice_ml.Data(dataframe=d, continuous_features=feats, outcome_name="y")
    exp = dice_ml.Dice(data, dice_ml.Model(model=pipe, backend="sklearn"), method="random")
    rows = []
    for i, (ix, row) in enumerate(q.iterrows()):
        try:
            r = exp.generate_counterfactuals(row.to_frame().T, total_CFs=3, desired_class=0, features_to_vary=vary,
                                             permitted_range=rng, random_seed=cfg["seed"] + i, verbose=False)
            cf = r.cf_examples_list[0].final_cfs_df
        except Exception as exc:
            log(f"DiCE failed for case {ix}: {exc}")
            continue
        if cf is None:
            continue
        for k, c in cf.iterrows():
            rec = {"case": int(ix), "cf": int(k)}
            for f in feats:
                rec[f"orig_{f}"], rec[f"cf_{f}"] = float(row[f]), float(c[f])
                rec[f"delta_{f}"] = float(c[f]) - float(row[f])
            rows.append(rec)
    if not rows:
        return
    C = pd.DataFrame(rows)
    C.to_csv(cfg.results / "dice_counterfactuals.csv", index=False)
    summ = pd.DataFrame({f: {"pct_cfs_changing": float((C[f"delta_{f}"].abs() > 1e-9).mean() * 100),
                             "median_change_when_changed": float(C.loc[C[f"delta_{f}"].abs() > 1e-9, f"delta_{f}"].median())
                             if (C[f"delta_{f}"].abs() > 1e-9).any() else 0.0} for f in vary}).T
    summ.to_csv(cfg.results / "dice_summary.csv")
    log(f"DiCE: {C.case.nunique()} High-risk cases, {len(C)} counterfactuals\n{summ.round(2).to_string()}")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--lime-seeds", type=int, default=5)
    ap.add_argument("--dice-n", type=int, default=30)
    a = ap.parse_args()
    cfg = load_config(a.config, a.fast)
    main(cfg, 2 if a.fast else a.lime_seeds, 5 if a.fast else a.dice_n)
