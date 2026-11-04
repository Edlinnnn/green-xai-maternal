"""Nested, repeated cross-validation with Optuna tuning and energy accounting."""
from __future__ import annotations

import time

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

from .config import Cfg, log
from .energy import EnergyMeter
from .metrics import binary_metrics, multiclass_metrics, threshold_for_sensitivity
from .models import build_pipeline, suggest


def _score(metric: str, y, proba) -> float:
    if metric == "f1_macro":
        return f1_score(y, proba.argmax(1), average="macro")
    if metric == "average_precision":
        return average_precision_score(y, proba[:, 1])
    if metric == "roc_auc":
        return roc_auc_score(y, proba[:, 1])
    raise KeyError(metric)


def _pipe(cfg, name, params, n_classes, y_train):
    return build_pipeline(name, params, n_classes, cfg["seed"], cfg["resampling"],
                          min_class_count=int(np.bincount(np.asarray(y_train)).min()))


def tune(cfg: Cfg, name: str, X, y, metric: str, n_trials: int | None = None, seed: int | None = None) -> dict:
    """Optuna search with an inner stratified K-fold. Returns best params ({} if 0 trials)."""
    if n_trials is None:
        n_trials = (cfg["cv"].get("trials_override") or {}).get(name, cfg["cv"]["optuna_trials"])
    if n_trials <= 0:
        return {}
    seed = cfg["seed"] if seed is None else seed
    n_classes = int(len(np.unique(y)))
    inner = StratifiedKFold(cfg["cv"]["inner_folds"], shuffle=True, random_state=seed)

    def objective(trial):
        params = suggest(name, trial)
        scores = []
        for tr, va in inner.split(X, y):
            pipe = _pipe(cfg, name, params, n_classes, y.iloc[tr])
            pipe.fit(X.iloc[tr], y.iloc[tr])
            scores.append(_score(metric, y.iloc[va], pipe.predict_proba(X.iloc[va])))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def inner_oof_proba(cfg, name, params, X, y, seed):
    n_classes = int(len(np.unique(y)))
    inner = StratifiedKFold(cfg["cv"]["inner_folds"], shuffle=True, random_state=seed)
    return cross_val_predict(_pipe(cfg, name, params, n_classes, y), X, y, cv=inner, method="predict_proba")


def fit_tuned(cfg: Cfg, name: str, X, y, task: str, meter: EnergyMeter | None = None, seed: int | None = None):
    """Tune on (X, y), refit, choose binary threshold on inner OOF. Returns (pipe, params, thr, energy dict)."""
    seed = cfg["seed"] if seed is None else seed
    metric = cfg["tasks"][task]["tuning_metric"]
    n_classes = int(len(np.unique(y)))
    energy = {}
    if meter is not None:
        holder = {}
        m = meter.measure(lambda: holder.setdefault("p", tune(cfg, name, X, y, metric, seed=seed)), amortise=False)
        params = holder["p"]
        energy["tune_kwh"], energy["tune_s"] = m.kwh, m.seconds
    else:
        params = tune(cfg, name, X, y, metric, seed=seed)
    thr = 0.5
    if task == "binary":
        oof = inner_oof_proba(cfg, name, params, X, y, seed)[:, 1]
        thr = threshold_for_sensitivity(y.values, oof, cfg["tasks"]["binary"]["target_sensitivity"])
    pipe = _pipe(cfg, name, params, n_classes, y)
    if meter is not None:
        m = meter.measure(lambda: clone(pipe).fit(X, y))
        energy["train_kwh"], energy["train_s"], energy["train_reps"] = m.kwh, m.seconds, m.repeats
    pipe.fit(X, y)
    return pipe, params, thr, energy


def measure_inference(cfg: Cfg, meter: EnergyMeter, pipe, X) -> dict:
    """Energy to score `inference_batch` women (rows resampled from X)."""
    nb = int(cfg["energy"]["inference_batch"])
    Xb = X.sample(nb, replace=True, random_state=cfg["seed"]) if len(X) else X
    m = meter.measure(lambda: pipe.predict_proba(Xb))
    return {"infer_kwh_per_batch": m.kwh, "infer_s_per_batch": m.seconds}


def nested_cv(cfg: Cfg, name: str, X: pd.DataFrame, y: pd.Series, task: str, meter: EnergyMeter):
    """Repeated stratified outer CV; full tuning inside every outer training fold.

    Returns (rows: list[dict] one per outer split, oof: DataFrame of out-of-fold probabilities).
    """
    c = cfg["cv"]
    outer = RepeatedStratifiedKFold(n_splits=c["outer_folds"], n_repeats=c["outer_repeats"], random_state=cfg["seed"])
    rows, oofs = [], []
    for split_id, (tr, te) in enumerate(outer.split(X, y)):
        rep, fold = divmod(split_id, c["outer_folds"])
        t0 = time.time()
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        pipe, params, thr, en = fit_tuned(cfg, name, Xtr, ytr, task, meter, seed=cfg["seed"] + split_id)
        proba = pipe.predict_proba(Xte)
        en.update(measure_inference(cfg, meter, pipe, Xte))
        if task == "multiclass":
            met = multiclass_metrics(yte.values, proba)
        else:
            met = binary_metrics(yte.values, proba[:, 1], thr)
            m05 = binary_metrics(yte.values, proba[:, 1], 0.5)
            met.update({f"{k}@0.5": v for k, v in m05.items() if k in ("sensitivity", "specificity", "f1", "f2")})
        rows.append({"model": name, "task": task, "split": split_id, "repeat": rep, "fold": fold,
                     "n_train": len(tr), "n_test": len(te), "params": str(params), **met, **en})
        o = pd.DataFrame({"model": name, "repeat": rep, "fold": fold, "idx": te, "y": yte.values})
        for k in range(proba.shape[1]):
            o[f"p{k}"] = proba[:, k]
        if task == "binary":
            o["threshold"] = thr
        oofs.append(o)
        log(f"  {name:5s} {task:10s} split {split_id + 1:2d}/{c['outer_folds'] * c['outer_repeats']}"
            f"  {'F1m' if task == 'multiclass' else 'Sens'}={met.get('f1_macro', met.get('sensitivity')):.3f}"
            f"  ({time.time() - t0:.1f}s)")
    return rows, pd.concat(oofs, ignore_index=True)
