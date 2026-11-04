"""SHAP / LIME helpers that work for every model in the zoo."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import TREE_MODELS, final_estimator, transform_for_model


def shap_values(pipe, model_name: str, X_bg: pd.DataFrame, X: pd.DataFrame, class_idx: int,
                interactions: bool = False, max_evals: int | None = None):
    """Return (n, f) SHAP values for `class_idx` (and optional (n, f, f) interaction values for trees)."""
    import shap

    feats = list(X.columns)
    if model_name in TREE_MODELS:
        est = final_estimator(pipe)
        Z = transform_for_model(pipe, X)
        expl = shap.TreeExplainer(est)
        sv = expl.shap_values(Z)
        sv = _pick(sv, class_idx)
        inter = None
        if interactions:
            try:
                iv = expl.shap_interaction_values(Z)
                inter = _pick(iv, class_idx, inter=True)
            except Exception:
                inter = None
        return np.asarray(sv), inter
    bg = X_bg.sample(min(100, len(X_bg)), random_state=0)

    def f(A):
        return pipe.predict_proba(pd.DataFrame(A, columns=feats))[:, class_idx]

    ex = shap.Explainer(f, shap.maskers.Independent(bg.values), algorithm="permutation")
    out = ex(X.values, max_evals=max_evals or max(200, 2 * len(feats) + 1), silent=True)
    return np.asarray(out.values), None


def _pick(v, k, inter=False):
    if isinstance(v, list):
        return v[k] if len(v) > 1 else v[0]
    v = np.asarray(v)
    expected_ndim = 3 if inter else 2
    if v.ndim == expected_ndim + 1:   # trailing class axis
        return v[..., k]
    return v                          # binary model with a single log-odds output


def lime_weights(pipe, X_train: pd.DataFrame, X: pd.DataFrame, class_idx: int, seed: int = 0,
                 num_samples: int = 2000) -> np.ndarray:
    from lime.lime_tabular import LimeTabularExplainer

    feats = list(X.columns)
    ex = LimeTabularExplainer(X_train.values, feature_names=feats, mode="classification", discretize_continuous=False,
                              random_state=seed)

    def fn(A):
        return pipe.predict_proba(pd.DataFrame(A, columns=feats))

    W = np.zeros((len(X), len(feats)))
    for i, row in enumerate(X.values):
        e = ex.explain_instance(row, fn, labels=(class_idx,), num_features=len(feats), num_samples=num_samples)
        for fi, w in e.as_map()[class_idx]:
            W[i, fi] = w
    return W


def topk_jaccard(A: np.ndarray, B: np.ndarray, k: int = 3) -> np.ndarray:
    out = []
    for a, b in zip(np.abs(A), np.abs(B)):
        sa, sb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        out.append(len(sa & sb) / len(sa | sb))
    return np.array(out)


def kendalls_w(rank_matrix: np.ndarray) -> float:
    """rank_matrix: raters (models) x items (features), ranks 1..n."""
    m, n = rank_matrix.shape
    R = rank_matrix.sum(axis=0)
    S = ((R - R.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))
