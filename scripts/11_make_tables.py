"""Step 11 — turn result CSVs into LaTeX (booktabs) tables + one Markdown overview.

  python scripts/11_make_tables.py
Outputs: tables/*.tex  and  tables/RESULTS_OVERVIEW.md
Paste the .tex files into the IEEE/Elsevier template (needs \\usepackage{booktabs}).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.plots import label  # noqa: E402


def tex(df: pd.DataFrame, caption: str, lab: str, bold_max: list[str] = (), bold_min: list[str] = ()) -> str:
    cols = list(df.columns)
    best = {c: df[c].max() for c in bold_max if c in df and pd.api.types.is_numeric_dtype(df[c])}
    best.update({c: df[c].min() for c in bold_min if c in df and pd.api.types.is_numeric_dtype(df[c])})
    lines = ["\\begin{table}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{lab}}}", "\\footnotesize",
             "\\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            s = f"{v:.3f}" if isinstance(v, float) else str(v)
            s = s.replace("_", "\\_").replace("%", "\\%")
            if c in best and isinstance(v, float) and v == best[c]:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def ci(df, k):
    return df.apply(lambda r: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]", axis=1)


def main(cfg):
    R, T = cfg.results, cfg.tables
    md = ["# Results overview (auto-generated)\n"]

    def emit(name, df, caption, **kw):
        (T / f"{name}.tex").write_text(tex(df, caption, f"tab:{name}", **kw), encoding="utf-8")
        md.append(f"## {caption}\n\n{df.to_markdown(index=False, floatfmt='.3f')}\n")
        log(f"table {name}.tex")

    if (R / "audit_report.json").exists():
        a = json.loads((R / "audit_report.json").read_text())
        emit("t01_audit", pd.DataFrame([
            {"Item": "Raw records", "Value": a["n_raw"]},
            {"Item": "Exact duplicate rows", "Value": a["exact_duplicate_rows"]},
            {"Item": "Rows with conflicting labels", "Value": a["rows_in_conflicting_groups"]},
            {"Item": "Implausible values removed", "Value": sum(v["n"] for v in a["implausible"].values())},
            {"Item": "Unique records analysed", "Value": a["n_dedup"]},
            {"Item": "BodyTemp unit", "Value": a["bodytemp_unit_check"]["unit_inferred"]}]), "Data audit of the UCI dataset")
    if (R / "leakage_inflation.csv").exists():
        L = pd.read_csv(R / "leakage_inflation.csv")
        L["model"] = L.model.map(label)
        emit("t02_leakage", L, "Performance with duplicated records vs de-duplicated data")
    for task, keys in [("binary", ["auc", "average_precision", "sensitivity", "specificity", "brier"]),
                       ("multiclass", ["accuracy", "f1_macro", "auc_ovr_macro", "mcc", "recall_high"])]:
        p = R / f"summary_dedup_{task}.csv"
        if p.exists():
            S = pd.read_csv(p)
            out = pd.DataFrame({"Model": S.model.map(label)})
            for k in keys:
                out[k] = S[k]
            emit(f"t03_cv_{task}", out, f"Nested repeated CV, {task} task (mean over outer splits)",
                 bold_max=[k for k in keys if k != "brier"], bold_min=["brier"])
            out2 = pd.DataFrame({"Model": S.model.map(label), **{k: ci(S, k) for k in keys[:3]}})
            emit(f"t03b_cv_{task}_ci", out2, f"Nested CV, {task} task, mean [95\\% CI]")
        g = R / f"green_dedup_{task}.csv"
        if g.exists():
            G = pd.read_csv(g)
            G.insert(0, "Model", G.pop("model").map(label))
            emit(f"t04_green_{task}", G[["Model", "perf", "co2_train_mg", "co2_infer_mg_per_1000", "co2_lifecycle_g",
                                         "EEI_train", "EEI_lifecycle", "pareto_lifecycle", "rank_sum"]],
                 f"Green AI metrics ({task})", bold_max=["perf", "EEI_train", "EEI_lifecycle"],
                 bold_min=["co2_train_mg", "co2_lifecycle_g", "rank_sum"])
    for name, file, cap in [("t05_phenotypes", "phenotype_summary.csv", "Task B: drivers of High-risk predictions"),
                            ("t06_shap_lime", "shap_lime_agreement.csv", "SHAP-LIME agreement on the test set"),
                            ("t07_fairness", "fairness_summary.csv", "Fairness across maternal age groups"),
                            ("t08_deployment", "deployment.csv", "Deployment profile (binary models)"),
                            ("t09_external", "external_summary.csv", "Task C: external and disease-specific analyses")]:
        if (R / file).exists():
            D = pd.read_csv(R / file)
            if "model" in D:
                D["model"] = D.model.map(label)
            D = D[[c for c in D.columns if not c.startswith("share_")]]
            emit(name, D, cap)
    (T / "RESULTS_OVERVIEW.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
