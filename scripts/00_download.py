"""Step 00 — get the data.

  python scripts/00_download.py              # downloads UCI 863, prints instructions for Task C files
  python scripts/00_download.py --synthetic  # builds a SYNTHETIC stand-in dataset + config_demo.yaml
                                             # (only to test your installation; never report its numbers)
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from gxai.config import ROOT, base_parser, load_config, log  # noqa: E402

UCI_ZIP = "https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip"

EXTERNAL_HELP = """
Task C / external files (manual download — these sites need a browser click):

  1) External validation for Task A (high-risk pregnancy, Mendeley Data, Chayan 2024)
     https://data.mendeley.com/datasets/8k9pvpmykk/1   -> "Download All", unzip
     save the data file as:  data/external/maternal_highrisk_mendeley.csv  (or .xlsx; then edit config)

  2) Pre-eclampsia (Cambridge Baby Growth Study; Petry & Hughes; Apollo repository)
     https://www.repository.cam.ac.uk/handle/1810/288081   -> download the .xlsx
     save as:                data/external/cbgs_menarche_bp.xlsx

  3) Gestational diabetes (Dryad; Liang et al. 2024; doi:10.5061/dryad.rv15dv4g6)
     https://datadryad.org/dataset/doi:10.5061/dryad.rv15dv4g6
     -> Row_Data_for_the_Association_of_Functional_Polymorphisms_and_GDM.csv
     save as:                data/external/dryad_gdm.csv

Then run:  python scripts/10_external.py --inspect
and fill the column names under `external:` in config.yaml.
"""


def download_uci(cfg) -> None:
    out = cfg.data / cfg["uci"]["raw_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        log(f"UCI file already present: {out}")
        return
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=863)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv(out, index=False)
        log(f"saved via ucimlrepo -> {out} ({len(df)} rows)")
        return
    except Exception as exc:
        log(f"ucimlrepo route failed ({exc}); trying direct zip download")
    try:
        with urllib.request.urlopen(UCI_ZIP, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        pd.read_csv(z.open(name)).to_csv(out, index=False)
        log(f"saved via zip -> {out}")
    except Exception as exc:
        log(f"Automatic download failed ({exc}).\n  Download manually from https://archive.ics.uci.edu/dataset/863 "
            f"and save the CSV as {out}")


# ----------------------------------------------------------------------------- synthetic stand-in
def _synthetic_uci(rng, n_unique=452, n_total=1014) -> pd.DataFrame:
    risk = rng.choice([0, 1, 2], size=n_unique, p=[0.52, 0.28, 0.20])
    age = np.clip(rng.normal(27 + 6 * (risk == 2), 9), 13, 66).round()
    sbp = np.clip(rng.normal(110 + 8 * risk + 12 * (risk == 2) * rng.random(n_unique), 12), 70, 160).round(-1)
    dbp = np.clip(sbp * 0.68 + rng.normal(0, 7, n_unique), 49, 100).round()
    bs = np.clip(rng.normal(7 + 0.4 * risk + 5 * (risk == 2) * (rng.random(n_unique) > 0.45), 1.2), 6, 19).round(1)
    temp = np.where(rng.random(n_unique) < 0.12 + 0.15 * (risk == 2), rng.choice([100, 101, 102, 103], n_unique), 98.0)
    hr = np.clip(rng.normal(73 + 3 * risk, 6), 60, 90).round()
    d = pd.DataFrame({"Age": age, "SystolicBP": sbp, "DiastolicBP": dbp, "BS": bs, "BodyTemp": temp,
                      "HeartRate": hr, "RiskLevel": pd.Series(risk).map({0: "low risk", 1: "mid risk", 2: "high risk"})})
    d = d.drop_duplicates().reset_index(drop=True)
    extra = d.sample(n_total - len(d) - 2, replace=True, weights=np.where(d.RiskLevel == "high risk", 2.0, 1.0),
                     random_state=1)
    bad = d.sample(2, random_state=2).assign(HeartRate=7)
    return pd.concat([d, extra, bad]).sample(frac=1, random_state=3).reset_index(drop=True)


def _synthetic_external(rng):
    n = 420
    pe = rng.random(n) < 0.12
    sbp = rng.normal(112 + 14 * pe, 10)
    ext_pe = pd.DataFrame({"mat_age": rng.normal(32 + 2 * pe, 4).round(), "sbp_wk12": sbp.round(),
                           "dbp_wk12": (sbp * 0.62 + rng.normal(0, 6, n)).round(),
                           "fasting_glucose": rng.normal(4.4 + 0.2 * pe, 0.4).round(2), "bmi": rng.normal(24 + 3 * pe, 4).round(1),
                           "preeclampsia": pe.astype(int)})
    ext_pe.loc[rng.choice(n, 25, replace=False), "fasting_glucose"] = np.nan
    n = 600
    g = rng.random(n) < 0.45
    ext_gdm = pd.DataFrame({"ID": range(n), "Group": g.astype(int),
                            "FPG": rng.normal(4.5 + 0.8 * g, 0.5).round(2), "1hPG": rng.normal(7.5 + 2.5 * g, 1.2).round(2),
                            "2hPG": rng.normal(6.4 + 2.0 * g, 1.0).round(2), "HbA1c": rng.normal(5.0 + 0.35 * g, 0.35).round(2),
                            "SBP": rng.normal(112 + 3 * g, 10).round(), "DBP": rng.normal(70 + 2 * g, 8).round(),
                            "TG": rng.normal(2.2 + 0.5 * g, 0.7).round(2), "TC": rng.normal(5.4 + 0.2 * g, 0.9).round(2),
                            "HDL-c": rng.normal(1.8 - 0.1 * g, 0.4).round(2), "LDL-c": rng.normal(2.9 + 0.2 * g, 0.7).round(2)})
    n = 500
    h = rng.random(n) < 0.3
    sbp = rng.normal(115 + 22 * h, 12)
    ext_hr = pd.DataFrame({"Age": rng.normal(26 + 4 * h, 6).round(), "Systolic BP": sbp.round(),
                           "Diastolic": (sbp * 0.66 + rng.normal(0, 6, n)).round(),
                           "Blood Sugar (mg/dL)": rng.normal(100 + 35 * h * (rng.random(n) > 0.5), 15).round(),
                           "Risk": np.where(h, "High", "Low")})
    return ext_pe, ext_gdm, ext_hr


def build_synthetic(cfg_path: Path) -> None:
    rng = np.random.default_rng(7)
    d = ROOT / "data_demo"
    (d / "raw").mkdir(parents=True, exist_ok=True)
    (d / "external").mkdir(parents=True, exist_ok=True)
    _synthetic_uci(rng).to_csv(d / "raw" / "maternal_health_risk.csv", index=False)
    pe, gdm, hr = _synthetic_external(rng)
    pe.to_excel(d / "external" / "cbgs_menarche_bp.xlsx", index=False)
    gdm.to_csv(d / "external" / "dryad_gdm.csv", index=False)
    hr.to_csv(d / "external" / "maternal_highrisk_mendeley.csv", index=False)

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update({"data_dir": "data_demo", "results_dir": "results_demo", "figures_dir": "figures_demo",
                "models_dir": "models_demo", "tables_dir": "tables_demo"})
    ex = cfg["external"]
    ex["highrisk_ext"]["columns"] = {"Age": "Age", "SystolicBP": "Systolic BP", "DiastolicBP": "Diastolic",
                                     "BS": "Blood Sugar (mg/dL)", "BodyTemp": None, "HeartRate": None}
    ex["highrisk_ext"]["outcome"] = "Risk"
    ex["preeclampsia"]["columns"] = {"Age": "mat_age", "SystolicBP": "sbp_wk12", "DiastolicBP": "dbp_wk12",
                                     "BS": "fasting_glucose"}
    ex["preeclampsia"]["extra_features"] = ["bmi"]
    ex["preeclampsia"]["outcome"] = "preeclampsia"
    with open(ROOT / "config_demo.yaml", "w", encoding="utf-8") as f:
        f.write("# AUTO-GENERATED by 00_download.py --synthetic. SYNTHETIC DATA — for installation tests only.\n")
        yaml.safe_dump(cfg, f, sort_keys=False)
    log("synthetic data written to data_demo/ and config_demo.yaml created.\n"
        "  Test the whole pipeline with:  python run_all.py --config config_demo.yaml --fast")


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if a.synthetic:
        build_synthetic(Path(a.config))
    else:
        download_uci(load_config(a.config))
        print(EXTERNAL_HELP)
