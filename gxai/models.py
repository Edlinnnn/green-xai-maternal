"""Model zoo, Optuna search spaces and leakage-safe pipelines.

Every pipeline = median imputer -> StandardScaler -> [SMOTE] -> classifier.
imblearn's Pipeline applies SMOTE only during fit, so resampling never touches
validation or test folds, and the scaler is always fit on the training fold only.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = {
    "lr": "Logistic Regression",
    "svm": "SVM (RBF)",
    "dt": "Decision Tree",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "cat": "CatBoost",
    "ebm": "Explainable Boosting",
    "mlp": "MLP",
}
TREE_MODELS = {"dt", "rf", "xgb", "lgbm", "cat"}


def available(models: list[str]) -> list[str]:
    ok = []
    for m in models:
        try:
            make_estimator(m, {}, n_classes=2, seed=0, class_weight=None)
            ok.append(m)
        except ImportError:
            print(f"[gxai] model '{m}' skipped (package not installed)")
    return ok


def make_estimator(name: str, p: dict, n_classes: int, seed: int, class_weight):
    if name == "lr":
        return LogisticRegression(C=p.get("C", 1.0), max_iter=3000, class_weight=class_weight, random_state=seed)
    if name == "svm":
        return SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), probability=True,
                   class_weight=class_weight, random_state=seed)
    if name == "dt":
        return DecisionTreeClassifier(max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1),
                                      ccp_alpha=p.get("ccp_alpha", 0.0), class_weight=class_weight, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 100), max_depth=p.get("max_depth"),
                                      min_samples_leaf=p.get("min_samples_leaf", 1),
                                      max_features=p.get("max_features", "sqrt"),
                                      class_weight=class_weight, n_jobs=1, random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=p.get("n_estimators", 100), learning_rate=p.get("learning_rate", 0.1),
                             max_depth=p.get("max_depth", 6), subsample=p.get("subsample", 1.0),
                             colsample_bytree=p.get("colsample_bytree", 1.0), min_child_weight=p.get("min_child_weight", 1),
                             reg_lambda=p.get("reg_lambda", 1.0), n_jobs=1, random_state=seed, verbosity=0,
                             eval_metric="mlogloss" if n_classes > 2 else "logloss", tree_method="hist")
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=p.get("n_estimators", 100), learning_rate=p.get("learning_rate", 0.1),
                              num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
                              subsample=p.get("subsample", 1.0), subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 1.0),
                              class_weight=class_weight, n_jobs=1, random_state=seed, verbose=-1)
    if name == "cat":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=p.get("iterations", 200), depth=p.get("depth", 6),
                                  learning_rate=p.get("learning_rate", 0.1), l2_leaf_reg=p.get("l2_leaf_reg", 3.0),
                                  auto_class_weights="Balanced" if class_weight else None,
                                  thread_count=1, random_seed=seed, verbose=0, allow_writing_files=False)
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier

        return ExplainableBoostingClassifier(max_bins=p.get("max_bins", 256),
                                             interactions=p.get("interactions", 3) if n_classes == 2 else 0,
                                             learning_rate=p.get("learning_rate", 0.015), outer_bags=p.get("outer_bags", 4),
                                             n_jobs=1, random_state=seed)
    if name == "mlp":
        hidden = p.get("hidden", "32")
        hidden = tuple(int(h) for h in str(hidden).split("-"))
        return MLPClassifier(hidden_layer_sizes=hidden, alpha=p.get("alpha", 1e-4),
                             learning_rate_init=p.get("lr_init", 1e-3), max_iter=1500, early_stopping=True,
                             random_state=seed)
    raise KeyError(name)


def suggest(name: str, trial) -> dict:
    f, i, c = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    if name == "lr":
        return {"C": f("C", 1e-3, 1e2, log=True)}
    if name == "svm":
        return {"C": f("C", 1e-2, 1e3, log=True), "gamma": f("gamma", 1e-4, 1e1, log=True)}
    if name == "dt":
        return {"max_depth": c("max_depth", [2, 3, 4, 5, 6, 8, 10, 15, None]),
                "min_samples_leaf": i("min_samples_leaf", 1, 20), "ccp_alpha": f("ccp_alpha", 1e-5, 5e-2, log=True)}
    if name == "rf":
        return {"n_estimators": i("n_estimators", 50, 500, step=50), "max_depth": c("max_depth", [3, 5, 8, 12, 20, None]),
                "min_samples_leaf": i("min_samples_leaf", 1, 10), "max_features": c("max_features", ["sqrt", "log2", None])}
    if name == "xgb":
        return {"n_estimators": i("n_estimators", 50, 500, step=50), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "max_depth": i("max_depth", 2, 8), "subsample": f("subsample", 0.6, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.6, 1.0), "min_child_weight": i("min_child_weight", 1, 10),
                "reg_lambda": f("reg_lambda", 1e-3, 10, log=True)}
    if name == "lgbm":
        return {"n_estimators": i("n_estimators", 50, 500, step=50), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": i("num_leaves", 4, 64), "min_child_samples": i("min_child_samples", 5, 40),
                "subsample": f("subsample", 0.6, 1.0), "colsample_bytree": f("colsample_bytree", 0.6, 1.0)}
    if name == "cat":
        return {"iterations": i("iterations", 100, 600, step=50), "depth": i("depth", 3, 8),
                "learning_rate": f("learning_rate", 0.01, 0.3, log=True), "l2_leaf_reg": f("l2_leaf_reg", 1, 10, log=True)}
    if name == "ebm":
        return {"interactions": i("interactions", 0, 5), "learning_rate": f("learning_rate", 0.005, 0.05, log=True),
                "max_bins": c("max_bins", [64, 128, 256])}
    if name == "mlp":
        return {"hidden": c("hidden", ["16", "32", "64", "32-16", "64-32"]), "alpha": f("alpha", 1e-6, 1e-1, log=True),
                "lr_init": f("lr_init", 1e-4, 1e-2, log=True)}
    raise KeyError(name)


def build_pipeline(name: str, params: dict, n_classes: int, seed: int, resampling: str = "smote",
                   min_class_count: int | None = None) -> Pipeline:
    cw = "balanced" if resampling == "class_weight" else None
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if resampling == "smote":
        k = 5 if min_class_count is None else max(1, min(5, min_class_count - 1))
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=k)))
    steps.append(("clf", make_estimator(name, params, n_classes, seed, cw)))
    return Pipeline(steps)


def final_estimator(pipe: Pipeline):
    return pipe.named_steps["clf"]


def transform_for_model(pipe: Pipeline, X) -> np.ndarray:
    """Apply the fitted pre-processing (impute + scale), i.e. what the classifier actually sees."""
    Z = pipe.named_steps["impute"].transform(X)
    return pipe.named_steps["scale"].transform(Z)


def predict_proba_fn(pipe: Pipeline) -> Callable:
    return pipe.predict_proba
