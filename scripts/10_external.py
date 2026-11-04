"""Step 10 — Task C: external validation + disease-specific models (pre-eclampsia, GDM).

  python scripts/10_external.py --inspect          # print sheets/columns of the downloaded files, then edit config.yaml
  python scripts/10_external.py                    # run everything that is configured
  python scripts/10_external.py --only gdm         # one analysis: highrisk_ext | preeclampsia | gdm

C0 highrisk_ext : model trained on UCI (shared features only) -> tested on an independent high-risk cohort
                  (discrimination, calibration-in-the-large, calibration slope, recalibration, local retraining)
C1 preeclampsia : nested CV on a cohort with CONFIRMED pre-eclampsia diagnoses
C2 gdm          : nested CV on a cohort with CONFIRMED GDM; OGTT columns that define the diagnosis are excluded
                  (primary) and then included (contrast) to quantify diagnostic-criterion leakage
All three report SHAP shares of blood-pressure vs glycemic features -> links back to Task B phenotypes.
"""
import ast
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from gxai.config import Cfg, base_parser, load_config, log  # noqa: E402
from gxai.cv import _pipe, fit_tuned, nested_cv  # noqa: E402
from gxai.data import inspect_file, load_external, load_processed, xy  # noqa: E402
from gxai.energy import EnergyMeter  # noqa: E402
from gxai.explain import shap_values  # noqa: E402
from gxai.metrics import binary_metrics, bootstrap_ci, mean_ci  # noqa: E402
from gxai.models import available  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

BP = ("SystolicBP", "DiastolicBP", "MAP")               # matched as prefixes, so "SBP(mmHg)"-style names
GLY = ("BS", "HbA1c", "FPG", "1hPG", "2hPG")             # are counted too


def _is(col, prefixes) -> bool:
    return any(str(col).startswith(p) for p in prefixes)


def small_cfg(cfg, y):
    c = Cfg(copy.deepcopy(dict(cfg)))
    n_pos = int(min(y.sum(), len(y) - y.sum()))
    c["cv"]["outer_folds"] = max(2, min(c["cv"]["outer_folds"], n_pos // 2))
    c["cv"]["inner_folds"] = max(2, min(c["cv"]["inner_folds"], n_pos // 4))
    if n_pos < 30 and c["resampling"] == "smote":
        c["resampling"] = "class_weight"
        log(f"  only {n_pos} minority cases -> using class_weight instead of SMOTE, {c['cv']['outer_folds']} outer folds")
    return c


def shap_shares(cfg, m, params, X, y):
    pipe = _pipe(cfg, m, params, 2, y).fit(X, y)
    sv, _ = shap_values(pipe, m, X, X, 1)
    g = pd.Series(np.abs(sv).mean(0), index=X.columns)
    share = g / g.sum()
    return {"bp_share": float(share[[c for c in X.columns if _is(c, BP)]].sum()),
            "glycemic_share": float(share[[c for c in X.columns if _is(c, GLY)]].sum()),
            **{f"share_{k}": float(v) for k, v in share.items()}}


def within_cohort(cfg, key, X, y, models, tag, meter):
    c = small_cfg(cfg, y)
    rows, summ = [], []
    for m in models:
        log(f"  {tag}: nested CV {m}")
        r, _ = nested_cv(c, m, X, y, "binary", meter)
        R = pd.DataFrame(r)
        rows.append(R)
        auc, lo, hi = mean_ci(R.auc.values)
        params = ast.literal_eval(R.params.iloc[0])
        summ.append({"analysis": tag, "model": m, "n": len(X), "n_pos": int(y.sum()), "features": ",".join(X.columns),
                     "auc": auc, "auc_lo": lo, "auc_hi": hi, "ap": R.average_precision.mean(),
                     "sensitivity": R.sensitivity.mean(), "specificity": R.specificity.mean(), "brier": R.brier.mean(),
                     "train_kwh": R.train_kwh.median(), **shap_shares(c, m, params, X, y)})
    pd.concat(rows).to_csv(cfg.results / f"external_cv_{tag}.csv", index=False)
    return summ


def external_validation(cfg, X_ext, y_ext, models, meter):
    feats = [f for f in cfg["uci"]["features"] if f in X_ext.columns]
    log(f"  C0 shared features: {feats}")
    Xu, yu = xy(cfg, load_processed(cfg, "dedup"), "binary", features=feats)
    out = []
    for m in models:
        pipe, params, thr, _ = fit_tuned(cfg, m, Xu, yu, "binary")
        p = pipe.predict_proba(X_ext[feats])[:, 1]
        met = binary_metrics(y_ext.values, p, thr)
        _, lo, hi = bootstrap_ci(roc_auc_score, y_ext.values, p, n=cfg["fairness"]["bootstrap"], seed=cfg["seed"])
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        slope = LogisticRegression(C=1e6).fit(logit, y_ext).coef_[0, 0]
        recal = cross_val_predict(LogisticRegression(C=1e6), logit, y_ext,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=cfg["seed"]), method="predict_proba")[:, 1]
        rec = binary_metrics(y_ext.values, recal, 0.5)
        out.append({"analysis": "C0_external_validation", "model": m, "n": len(y_ext), "n_pos": int(y_ext.sum()),
                    "features": ",".join(feats), "auc": met["auc"], "auc_lo": lo, "auc_hi": hi,
                    "ap": met["average_precision"], "sensitivity": met["sensitivity"], "specificity": met["specificity"],
                    "brier": met["brier"], "calib_in_the_large": float(p.mean() - y_ext.mean()), "calib_slope": float(slope),
                    "brier_after_recalibration": rec["brier"], **shap_shares(cfg, m, params, Xu, yu)})
        log(f"  C0 {m}: external AUC={met['auc']:.3f} [{lo:.3f}-{hi:.3f}] sens@internal-thr={met['sensitivity']:.2f}")
    return out


def main(cfg, only):
    meter = EnergyMeter(cfg)
    ext = cfg["external"]
    models = available(ext["gdm"].get("external_models", ["lr", "rf", "xgb"]))
    summary = []
    todo = only or ["highrisk_ext", "preeclampsia", "gdm"]
    for key in todo:
        if ext[key].get("outcome") is None or not (cfg.data / ext[key]["file"]).exists():
            log(f"skip {key}: file missing or outcome column not set in config.yaml")
            continue
        X, y, info = load_external(cfg, key)
        log(f"== {key}: n={info['n']}  positives={info['n_pos']}  features={list(X.columns)}")
        (cfg.results / f"external_info_{key}.json").write_text(json.dumps(info, indent=2, default=str))
        if key == "highrisk_ext":
            summary += external_validation(cfg, X, y, models, meter)
            c = small_cfg(cfg, y)
            for m in models[:2]:
                r, _ = nested_cv(c, m, X, y, "binary", meter)
                summary.append({"analysis": "C0_local_retraining", "model": m, "n": len(X), "n_pos": int(y.sum()),
                                "auc": float(np.mean([q["auc"] for q in r]))})
        elif key == "preeclampsia":
            summary += within_cohort(cfg, key, X, y, models, "C1_preeclampsia", meter)
        else:
            summary += within_cohort(cfg, key, X, y, models, "C2_gdm_no_diagnostic", meter)
            Xd, yd, _ = load_external(cfg, key, include_diagnostic=True)
            if Xd.shape[1] > X.shape[1]:
                summary += within_cohort(cfg, key, Xd, yd, models[:2], "C2_gdm_WITH_diagnostic_leaky", meter)
    if summary:
        S = pd.DataFrame(summary)
        S.to_csv(cfg.results / "external_summary.csv", index=False)
        cols = [c for c in ["analysis", "model", "n", "n_pos", "auc", "auc_lo", "auc_hi", "sensitivity", "bp_share",
                            "glycemic_share"] if c in S]
        log(f"Task C summary:\n{S[cols].round(3).to_string(index=False)}")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--only", nargs="*", choices=["highrisk_ext", "preeclampsia", "gdm"])
    a = ap.parse_args()
    cfg = load_config(a.config, a.fast)
    if a.inspect:
        for k, e in cfg["external"].items():
            print(f"\n##### {k}  ->  {cfg.data / e['file']}")
            inspect_file(cfg.data / e["file"])
    else:
        main(cfg, a.only)
