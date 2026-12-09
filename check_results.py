"""
check_results.py  --  collects every number used in Tables 4-10 of the paper into ONE text file.

Usage (from the project root, the folder that contains results/):
    python check_results.py
Output:
    results_check.txt   (upload this file to Claude, or compare it with the tables yourself)
"""
from pathlib import Path

import pandas as pd

R = Path("results")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

SECTIONS = [
    ("Table 4  Leakage inflation (with vs without duplicates)", "leakage_inflation.csv", None),
    ("Table 5a Binary task summary (de-duplicated)", "summary_dedup_binary.csv", None),
    ("Table 5b Three-class task summary (de-duplicated)", "summary_dedup_multiclass.csv", None),
    ("Section 4.2 Friedman / Nemenyi / DeLong", "delong_dedup_binary.csv", None),
    ("Table 6  Energy and carbon (binary, de-duplicated)", "green_dedup_binary.csv", 0),
    ("Section 4.3 Grid scenarios", "grid_scenarios_dedup_binary.csv", 0),
    ("Section 4.4 Global SHAP shares (binary)", "shap_global_binary.csv", 0),
    ("Table 7  SHAP-LIME agreement", "shap_lime_agreement.csv", None),
    ("Section 4.4 LIME stability", "lime_stability.csv", None),
    ("Section 4.4 DiCE summary", "dice_summary.csv", 0),
    ("Table 8  Phenotypes", "phenotype_summary.csv", 0),
    ("Section 4.5 SHAP interactions", "shap_interactions.csv", 0),
    ("Table 9a Fairness summary", "fairness_summary.csv", 0),
    ("Table 9b Deployment", "deployment.csv", None),
    ("Section 4.6 Robustness", "robustness.csv", None),
    ("Table 10 External validation", "external_summary.csv", None),
]

lines = []
for title, fname, idx in SECTIONS:
    p = R / fname
    lines.append("=" * 100)
    lines.append(f"{title}   [{fname}]")
    lines.append("=" * 100)
    if not p.exists():
        lines.append("  (file not found)")
        continue
    df = pd.read_csv(p, index_col=idx)
    if fname == "lime_stability.csv":
        lines.append(df.describe().round(3).to_string())
    elif fname == "robustness.csv" and len(df) > 60:
        lines.append(df.round(3).head(60).to_string())
        lines.append(f"  ... ({len(df)} rows in total)")
    else:
        lines.append(df.round(4).to_string())
    lines.append("")

# Friedman p-value and Nemenyi CD are saved in the stats JSON if present
for j in sorted(R.glob("*stats*.json")):
    lines.append("=" * 100)
    lines.append(f"Statistics file [{j.name}]")
    lines.append("=" * 100)
    lines.append(j.read_text()[:6000])

Path("results_check.txt").write_text("\n".join(lines), encoding="utf-8")
print("Written results_check.txt")