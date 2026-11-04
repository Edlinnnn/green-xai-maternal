"""Config loading, paths, seeding and small I/O helpers shared by every script."""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

FAST_OVERRIDES = {
    "cv": {"outer_folds": 3, "outer_repeats": 2, "inner_folds": 3, "optuna_trials": 4,
           "trials_override": {"ebm": 2, "cat": 2, "mlp": 2, "svm": 2}},
    "models": ["lr", "dt", "rf", "xgb"],
    "energy": {"measurement_runs": 3, "min_measure_seconds": 0.3},
    "robustness": {"repeats": 5},
    "fairness": {"bootstrap": 100},
    "external": {"gdm": {"external_models": ["lr", "rf"]}},
}


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


class Cfg(dict):
    """dict with attribute access and resolved paths."""

    def __getattr__(self, k):
        v = self[k]
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def path(self, key: str) -> Path:
        p = ROOT / self[key]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data(self) -> Path:
        return ROOT / self["data_dir"]

    @property
    def results(self) -> Path:
        return self.path("results_dir")

    @property
    def figures(self) -> Path:
        return self.path("figures_dir")

    @property
    def models_path(self) -> Path:
        return self.path("models_dir")

    @property
    def tables(self) -> Path:
        return self.path("tables_dir")


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--fast", action="store_true", help="tiny settings for a quick end-to-end check")
    return p


def load_config(path: str | os.PathLike, fast: bool = False) -> Cfg:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if fast:
        _deep_update(cfg, json.loads(json.dumps(FAST_OVERRIDES)))
    cfg = Cfg(cfg)
    seed_everything(cfg["seed"])
    quiet()
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def quiet() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    for stream in (sys.stdout, sys.stderr):      # Windows consoles default to cp1252 -> crash on non-Latin text
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    warnings.filterwarnings("ignore")
    for name in ["codecarbon", "optuna", "lightgbm", "shap", "matplotlib", "fontTools"]:
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
    except Exception:
        pass


def log(msg: str) -> None:
    print(f"[gxai] {msg}", flush=True)
