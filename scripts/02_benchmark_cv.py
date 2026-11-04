"""Step 02 — Task A benchmark: repeated nested CV for every model, both tasks, with energy per split.

  python scripts/02_benchmark_cv.py                       # all variants x tasks x models from config
  python scripts/02_benchmark_cv.py --variant dedup --task binary --models rf xgb
Outputs (per variant/task): results/cv_<variant>_<task>.csv  and  results/oof_<variant>_<task>.csv.gz
Re-running skips model/variant/task combinations already present unless --overwrite.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.cv import nested_cv  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.energy import EnergyMeter  # noqa: E402
from gxai.models import available  # noqa: E402


def main(cfg, variants, tasks, models, overwrite):
    meter = EnergyMeter(cfg)
    log(f"energy backend: {meter.backend}")
    for variant in variants:
        df = load_processed(cfg, variant)
        for task in tasks:
            X, y = xy(cfg, df, task)
            cv_path = cfg.results / f"cv_{variant}_{task}.csv"
            oof_path = cfg.results / f"oof_{variant}_{task}.csv.gz"
            done_rows = pd.read_csv(cv_path) if cv_path.exists() and not overwrite else pd.DataFrame()
            done_oof = pd.read_csv(oof_path) if oof_path.exists() and not overwrite else pd.DataFrame()
            vm = (cfg.get("variant_models") or {}).get(variant)
            for m in [x for x in models if vm is None or x in vm]:
                if not done_rows.empty and m in set(done_rows["model"]):
                    log(f"skip {variant}/{task}/{m} (already done)")
                    continue
                log(f"== {variant} | {task} | {m}  (n={len(X)}, positives/classes={y.value_counts().to_dict()})")
                rows, oof = nested_cv(cfg, m, X, y, task, meter)
                done_rows = pd.concat([done_rows, pd.DataFrame(rows)], ignore_index=True)
                done_oof = pd.concat([done_oof, oof], ignore_index=True)
                done_rows.to_csv(cv_path, index=False)          # checkpoint after every model
                done_oof.to_csv(oof_path, index=False, compression="gzip")
            key = "f1_macro" if task == "multiclass" else "sensitivity"
            summ = done_rows.groupby("model")[[key, "auc_ovr_macro" if task == "multiclass" else "auc"]].mean()
            log(f"summary {variant}/{task}:\n{summ.round(3).to_string()}")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--variant", nargs="*")
    ap.add_argument("--task", nargs="*", choices=["multiclass", "binary"])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.fast)
    main(cfg, a.variant or cfg["variants"], a.task or ["binary", "multiclass"],
         available(a.models or cfg["models"]), a.overwrite)
