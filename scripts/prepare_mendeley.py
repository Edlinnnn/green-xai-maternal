"""Clean the Mendeley high-risk pregnancy register (Chayan 2024) for external validation (Task C0).

  python scripts/prepare_mendeley.py

Input : data/external/maternal_highrisk_mendeley.xlsx   (Book2.xlsx from the Mendeley zip)
Output: data/external/maternal_highrisk_mendeley.csv          one row per woman (her LAST recorded visit)
        data/external/maternal_highrisk_mendeley_all_visits.csv  every visit (for reference only)

What it does
  * skips the "ANCC REGISTER" title row and uses the real header row
  * renames the Bengali headers to English (by column position, with sanity checks)
  * DROPS the patient-name column; names are used once, in memory, to build an anonymous
    woman id (name + age) so repeated visits of the same woman are not counted as separate women
  * splits blood pressure "110/70" into SystolicBP / DiastolicBP and parses numeric fields
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

SRC = ROOT / "data" / "external" / "maternal_highrisk_mendeley.xlsx"
OUT = ROOT / "data" / "external" / "maternal_highrisk_mendeley.csv"
OUT_ALL = ROOT / "data" / "external" / "maternal_highrisk_mendeley_all_visits.csv"

# column order in Book2.xlsx after the Name column
ENGLISH = ["Age", "Gravida", "TT_vaccine", "GestationalAge_wk", "Weight_kg", "Height_ftin", "BP",
           "Anemia", "Jaundice", "FetalPosition", "FetalMovement", "FetalHeartRate", "UrineAlbumin",
           "UrineSugar", "VDRL", "HBsAg", "HighRisk"]


def num(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def main():
    if not SRC.exists():
        sys.exit(f"{SRC} not found — move Book2.xlsx there first.")
    raw = pd.read_excel(SRC, header=1)
    name_col = raw.columns[0]
    if str(name_col).strip().lower() != "name":
        sys.exit(f"Expected the first column to be 'Name', got '{name_col}'. File layout differs — send the inspect output.")
    rest = raw.columns[1:]
    if len(rest) != len(ENGLISH):
        sys.exit(f"Expected {len(ENGLISH)} columns after Name, found {len(rest)}: {list(rest)}")
    d = raw[rest].copy()
    d.columns = ENGLISH

    bp_ok = d["BP"].astype(str).str.match(r"^\s*\d{2,3}\s*/\s*\d{2,3}\s*$").mean()
    if bp_ok < 0.8:
        sys.exit(f"Column 7 does not look like blood pressure (only {bp_ok:.0%} match 'nnn/nn'). Stop and check.")
    yn = d["HighRisk"].astype(str).str.strip().str.lower().isin(["yes", "no"]).mean()
    if yn < 0.95:
        sys.exit("Last column is not Yes/No — the high-risk label is not where expected.")

    # anonymous woman id (name never leaves this function)
    key = raw[name_col].astype(str).str.strip().str.lower() + "|" + raw[rest[0]].astype(str)
    d.insert(0, "woman_id", pd.factorize(key)[0] + 1)

    bp = d["BP"].astype(str).str.extract(r"(\d{2,3})\s*/\s*(\d{2,3})").astype(float)
    d.insert(d.columns.get_loc("BP"), "SystolicBP", bp[0])
    d.insert(d.columns.get_loc("BP"), "DiastolicBP", bp[1])
    d = d.drop(columns="BP")
    for c in ["Age", "GestationalAge_wk", "Weight_kg", "FetalHeartRate"]:
        d[c] = num(d[c])
    d["HighRisk"] = d["HighRisk"].astype(str).str.strip().str.capitalize()

    d.to_csv(OUT_ALL, index=False, encoding="utf-8")
    exact_dups = int(d.drop(columns="woman_id").duplicated().sum())
    last = (d.sort_values(["woman_id", "GestationalAge_wk"]).groupby("woman_id", as_index=False).tail(1)
            .sort_values("woman_id"))
    last.to_csv(OUT, index=False, encoding="utf-8")

    print(f"visits: {len(d)}   women (name+age): {d.woman_id.nunique()}   exact duplicate visit rows: {exact_dups}")
    print(f"saved one row per woman -> {OUT.name}  ({len(last)} rows)")
    print(f"HighRisk (per woman): {last.HighRisk.value_counts().to_dict()}")
    print(f"SystolicBP range {last.SystolicBP.min():.0f}-{last.SystolicBP.max():.0f}, "
          f"DiastolicBP range {last.DiastolicBP.min():.0f}-{last.DiastolicBP.max():.0f}, "
          f"Age range {last.Age.min():.0f}-{last.Age.max():.0f}")
    hi_bp = (last.SystolicBP >= 140) | (last.DiastolicBP >= 90)
    print("Label vs BP>=140/90 (checks how much the label is defined by BP):")
    print(pd.crosstab(last.HighRisk, hi_bp.rename("BP>=140/90")).to_string())


if __name__ == "__main__":
    main()
