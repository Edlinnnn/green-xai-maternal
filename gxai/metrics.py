"""Metrics, operating-threshold selection, calibration, decision curves and statistical tests."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, fbeta_score, log_loss, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)


# ----------------------------------------------------------------------------- metric sets
def multiclass_metrics(y, proba) -> dict:
    y = np.asarray(y)
    pred = proba.argmax(1)
    onehot = np.eye(proba.shape[1])[y]
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "auc_ovr_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
        "mcc": matthews_corrcoef(y, pred),
        "recall_high": recall_score(y == 2, pred == 2, zero_division=0),
        "precision_high": precision_score(y == 2, pred == 2, zero_division=0),
        "brier_multi": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "log_loss": log_loss(y, np.clip(proba, 1e-12, 1), labels=list(range(proba.shape[1]))),
    }


def binary_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "average_precision": average_precision_score(y, p) if y.sum() else np.nan,
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
        "fn": int(fn), "fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def threshold_for_sensitivity(y, p, target: float) -> float:
    """Highest threshold whose sensitivity >= target (chosen on TRAINING / inner-fold predictions)."""
    y = np.asarray(y).astype(int)
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))  # number of positives we may miss
    thr = pos[k] if k < len(pos) else pos[-1]
    return float(np.nextafter(thr, -np.inf))  # ensure >= keeps that positive


# ----------------------------------------------------------------------------- calibration / DCA
def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def net_benefit(y, p, thresholds) -> np.ndarray:
    y = np.asarray(y).astype(int)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * (t / (1 - t)))
    return np.array(out)


def net_benefit_treat_all(y, thresholds) -> np.ndarray:
    prev = np.mean(y)
    return np.array([prev - (1 - prev) * (t / (1 - t)) for t in thresholds])


# ----------------------------------------------------------------------------- statistical tests
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong_test(y, p1, p2) -> tuple[float, float, float]:
    """Paired DeLong test for two correlated ROC AUCs. Returns (auc1, auc2, p_value)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_compute_midrank(r) for r in pos])
    ty = np.array([_compute_midrank(r) for r in neg])
    tz = np.array([_compute_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    lvar = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if lvar <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(lvar)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


def corrected_resampled_ttest(diff, n_train: int, n_test: int) -> float:
    """Nadeau & Bengio (2003) corrected repeated k-fold t-test; diff = per-split score differences."""
    diff = np.asarray(diff, float)
    k = len(diff)
    mean, var = diff.mean(), diff.var(ddof=1)
    if var == 0:
        return 1.0
    t = mean / np.sqrt((1 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def mcnemar(y, pred1, pred2) -> float:
    from statsmodels.stats.contingency_tables import mcnemar as _mc

    c1, c2 = pred1 == y, pred2 == y
    table = [[np.sum(c1 & c2), np.sum(c1 & ~c2)], [np.sum(~c1 & c2), np.sum(~c1 & ~c2)]]
    return float(_mc(table, exact=True).pvalue)


def mean_ci(x, conf: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = x.mean()
    if len(x) < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf((1 + conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def bootstrap_ci(fn, y, p, n: int = 1000, seed: int = 0, conf: float = 0.95):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try:
            vals.append(fn(y[i], p[i]))
        except ValueError:
            continue
    lo, hi = np.nanpercentile(vals, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100])
    return float(fn(y, p)), float(lo), float(hi)
