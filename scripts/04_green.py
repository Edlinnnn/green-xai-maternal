"""Step 04 — Green AI analysis: emissions distributions, EEI variants, Pareto front, weight sweep, grid scenarios.

  python scripts/04_green.py [--variant dedup]
Needs step 02. Outputs:
  results/energy_runs_<variant>_<task>.csv   repeated training/inference measurements (cfg.energy.measurement_runs)
  results/green_<variant>_<task>.csv         per-model energy, CO2, EEI variants, Pareto flag, rank-sum
  results/grid_scenarios_<variant>_<task>.csv absolute CO2 under each grid intensity
  results/weight_sweep_<variant>_<task>.csv  ranking stability as accuracy/carbon weight changes
  figures/fig_pareto_*, fig_weight_sweep_*, fig_emissions_box_*
Note: EEI *rankings* are invariant to the grid factor (it multiplies every model equally);
grid scenarios change ABSOLUTE footprints — say this explicitly in the paper.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.cv import _pipe  # noqa: E402
from gxai.data import load_processed, xy  # noqa: E402
from gxai.energy import EnergyMeter  # noqa: E402
from gxai.plots import color, label, save  # noqa: E402

PERF = {"multiclass": ("f1_macro", "auc_ovr_macro"), "binary": ("average_precision", "auc")}


def repeated_runs(cfg, variant, task, cvdf, meter):
    df = load_processed(cfg, variant)
    X, y = xy(cfg, df, task)
    Xb = X.sample(int(cfg["energy"]["inference_batch"]), replace=True, random_state=0)
    rows = []
    for m, g in cvdf.groupby("model"):
        params = ast.literal_eval(g.sort_values("split")["params"].iloc[0])
        pipe = _pipe(cfg, m, params, len(np.unique(y)), y)
        pipe.fit(X, y)
        for r in range(int(cfg["energy"]["measurement_runs"])):
            tr = meter.measure(lambda: _pipe(cfg, m, params, len(np.unique(y)), y).fit(X, y))
            inf = meter.measure(lambda: pipe.predict_proba(Xb))
            rows.append({"model": m, "run": r, "train_kwh": tr.kwh, "train_s": tr.seconds, "train_reps": tr.repeats,
                         "infer_kwh_per_batch": inf.kwh, "infer_s_per_batch": inf.seconds})
        log(f"  energy runs done: {m}")
    return pd.DataFrame(rows)


def pareto_mask(perf, cost):
    perf, cost = np.asarray(perf), np.asarray(cost)
    keep = np.ones(len(perf), bool)
    for i in range(len(perf)):
        dominated = (perf >= perf[i]) & (cost <= cost[i]) & ((perf > perf[i]) | (cost < cost[i]))
        keep[i] = not dominated.any()
    return keep


def minmax(x):
    x = np.asarray(x, float)
    return np.zeros_like(x) if np.ptp(x) == 0 else (x - x.min()) / np.ptp(x)


def main(cfg, variants, skip_runs):
    e = cfg["energy"]
    I = e["grid_intensity"][e["primary_grid"]]
    meter = EnergyMeter(cfg)
    for variant in variants:
        for task in ["multiclass", "binary"]:
            p = cfg.results / f"cv_{variant}_{task}.csv"
            if not p.exists():
                continue
            cv = pd.read_csv(p)
            runs_p = cfg.results / f"energy_runs_{variant}_{task}.csv"
            if skip_runs and runs_p.exists():
                runs = pd.read_csv(runs_p)
            else:
                log(f"repeated energy measurements: {variant}/{task}")
                runs = repeated_runs(cfg, variant, task, cv, meter)
                runs.to_csv(runs_p, index=False)

            perf_k, auc_k = PERF[task]
            g = cv.groupby("model").agg(perf=(perf_k, "mean"), auc=(auc_k, "mean"), tune_kwh=("tune_kwh", "median"))
            r = runs.groupby("model").agg(train_kwh=("train_kwh", "median"), train_kwh_iqr=("train_kwh", lambda s: s.quantile(.75) - s.quantile(.25)),
                                          train_s=("train_s", "median"), infer_kwh=("infer_kwh_per_batch", "median"))
            t = g.join(r)
            t["co2_train_mg"] = t.train_kwh * I * 1e3
            t["co2_tune_mg"] = t.tune_kwh * I * 1e3
            t["co2_infer_mg_per_1000"] = t.infer_kwh * I * 1e3
            yearly = e["deployment_screenings_per_year"] / e["inference_batch"]
            t["co2_lifecycle_g"] = (t.tune_kwh + t.train_kwh + t.infer_kwh * yearly) * I
            t["EEI_train"] = t.perf / (t.co2_train_mg / 1e3)               # conference definition, metric / g
            t["EEI_lifecycle"] = t.perf / t.co2_lifecycle_g
            t["EEI_log"] = t.perf / np.log10(10 + t.co2_train_mg * 1e3)     # damped: metric / log10(10 + ug)
            t["pareto_train"] = pareto_mask(t.perf, t.co2_train_mg)
            t["pareto_lifecycle"] = pareto_mask(t.perf, t.co2_lifecycle_g)
            # rank-sum WITHOUT double counting: two predictive criteria + one carbon criterion
            t["rank_perf"] = t.perf.rank(ascending=False)
            t["rank_auc"] = t.auc.rank(ascending=False)
            t["rank_co2"] = t.co2_lifecycle_g.rank(ascending=True)
            t["rank_sum"] = t.rank_perf + t.rank_auc + t.rank_co2
            t = t.sort_values("rank_sum")
            t.to_csv(cfg.results / f"green_{variant}_{task}.csv")

            sc = pd.DataFrame({k: t.co2_lifecycle_g / I * v for k, v in e["grid_intensity"].items()})
            sc.to_csv(cfg.results / f"grid_scenarios_{variant}_{task}.csv")

            # weight sweep: score = w*perf + (1-w)*(1 - carbon), both min-max scaled (carbon on log scale)
            ws = np.linspace(0, 1, 21)
            perf_n, carb_n = minmax(t.perf), minmax(np.log10(t.co2_lifecycle_g))
            sweep = pd.DataFrame({w: pd.Series(w * perf_n + (1 - w) * (1 - carb_n), index=t.index).rank(ascending=False)
                                  for w in ws}).T
            sweep.index.name = "w_performance"
            sweep.to_csv(cfg.results / f"weight_sweep_{variant}_{task}.csv")
            tau = kendalltau(t.rank_sum, t.EEI_train.rank(ascending=False))[0]

            # --- figures
            fig, ax = plt.subplots(figsize=(4.8, 3.4))
            for m, row in t.iterrows():
                ax.scatter(row.co2_lifecycle_g, row.perf, s=60, color=color(m), edgecolor="k" if row.pareto_lifecycle else "none",
                           zorder=3)
                ax.annotate(label(m), (row.co2_lifecycle_g, row.perf), fontsize=7, xytext=(4, 3), textcoords="offset points")
            fr = t[t.pareto_lifecycle].sort_values("co2_lifecycle_g")
            ax.plot(fr.co2_lifecycle_g, fr.perf, "--", color="#555", lw=1, label="Pareto front")
            ax.set_xscale("log")
            ax.set_xlabel(f"Lifecycle CO$_2$e (g/yr, {e['primary_grid']} grid, log)")
            ax.set_ylabel(perf_k.replace("_", " "))
            ax.set_title(f"Performance–carbon trade-off ({task})")
            ax.legend()
            save(fig, cfg.figures, f"fig_pareto_{variant}_{task}")

            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            for m in sweep.columns:
                ax.plot(sweep.index, sweep[m], color=color(m), label=label(m), lw=1.5)
            ax.invert_yaxis()
            ax.set_xlabel("Weight on predictive performance (1 − weight on carbon)")
            ax.set_ylabel("Rank (1 = best)")
            ax.set_title("Ranking stability under accuracy/carbon weighting")
            ax.legend(fontsize=6, ncol=2)
            save(fig, cfg.figures, f"fig_weight_sweep_{variant}_{task}")

            fig, ax = plt.subplots(figsize=(4.8, 3.0))
            order = t.sort_values("co2_train_mg").index
            data = [runs[runs.model == m].train_kwh * I * 1e3 for m in order]
            try:
                ax.boxplot(data, orientation="horizontal", showfliers=False)   # matplotlib >= 3.10
            except TypeError:
                ax.boxplot(data, vert=False, showfliers=False)                 # older matplotlib
            ax.set_yticks(range(1, len(order) + 1), [label(m) for m in order])
            ax.set_xscale("log")
            ax.set_xlabel("Training CO$_2$e per fit (mg, log)")
            ax.set_title(f"Emissions over {int(cfg['energy']['measurement_runs'])} repeated measurements")
            save(fig, cfg.figures, f"fig_emissions_box_{variant}_{task}")
            log(f"{variant}/{task}: rank-sum order {list(t.index)}; Kendall tau(rank-sum, EEI_train)={tau:.2f}")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--variant", nargs="*")
    ap.add_argument("--skip-runs", action="store_true", help="reuse saved energy_runs files")
    a = ap.parse_args()
    cfg = load_config(a.config, a.fast)
    main(cfg, a.variant or ["dedup"], a.skip_runs)
