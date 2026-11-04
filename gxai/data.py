"""Loading, auditing and harmonising the UCI and external datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Cfg, log

MGDL_PER_MMOL = 18.016


# ----------------------------------------------------------------------------- UCI
def load_uci_raw(cfg: Cfg) -> pd.DataFrame:
    path = cfg.data / cfg["uci"]["raw_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/00_download.py` first "
            "(or place the UCI CSV there manually)."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df[cfg["uci"]["target"]] = df[cfg["uci"]["target"]].astype(str).str.strip().str.lower()
    return df


def audit_uci(cfg: Cfg, df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return (report, dedup_df, full_df). Both outputs are cleaned of implausible values."""
    u = cfg["uci"]
    feats, tgt = u["features"], u["target"]
    rep: dict = {"n_raw": len(df)}
    rep["class_counts_raw"] = df[tgt].value_counts().to_dict()
    rep["missing_values"] = int(df[feats + [tgt]].isna().sum().sum())

    # --- exact duplicates (features + label)
    exact_dup = df.duplicated(subset=feats + [tgt], keep="first")
    rep["exact_duplicate_rows"] = int(exact_dup.sum())
    rep["exact_duplicates_by_class"] = df[exact_dup][tgt].value_counts().to_dict()

    # --- feature-identical rows with conflicting labels
    g = df.groupby(feats)[tgt].nunique()
    conflict_keys = g[g > 1].index
    conflict_mask = df.set_index(feats).index.isin(conflict_keys)
    rep["rows_in_conflicting_groups"] = int(conflict_mask.sum())

    # --- plausibility
    implaus = pd.Series(False, index=df.index)
    rep["implausible"] = {}
    for f, (lo, hi) in u["plausible_ranges"].items():
        bad = (df[f] < lo) | (df[f] > hi)
        rep["implausible"][f] = {"n": int(bad.sum()), "values": sorted(df.loc[bad, f].unique().tolist())}
        implaus |= bad
    rep["bodytemp_unit_check"] = {
        "min": float(df["BodyTemp"].min()),
        "max": float(df["BodyTemp"].max()),
        "unit_inferred": "degF" if df["BodyTemp"].median() > 50 else "degC",
    }
    rep["bs_unit_check"] = {"min": float(df["BS"].min()), "max": float(df["BS"].max()), "unit_inferred": "mmol/L"}

    full = df.copy()
    if u["implausible_policy"] == "drop":
        full = full[~implaus]
    else:
        for f, (lo, hi) in u["plausible_ranges"].items():
            full[f] = full[f].clip(lo, hi)
    rep["n_after_plausibility"] = len(full)

    # --- dedup
    dedup = full.drop_duplicates(subset=feats + [tgt], keep="first")
    g2 = dedup.groupby(feats)[tgt]
    if u["conflicting_duplicates"] == "drop_all":
        nun = g2.transform("nunique")
        dedup = dedup[nun == 1]
    else:  # keep_majority: keep most frequent label among original rows
        maj = full.groupby(feats)[tgt].agg(lambda s: s.value_counts().idxmax()).rename("_maj")
        dedup = dedup.join(maj, on=feats)
        dedup = dedup[dedup[tgt] == dedup["_maj"]].drop(columns="_maj")
    rep["n_dedup"] = len(dedup)
    rep["class_counts_dedup"] = dedup[tgt].value_counts().to_dict()

    for d in (full, dedup):
        d["y3"] = d[tgt].map(u["label_map"]).astype(int)
        d["y2"] = (d["y3"] == 2).astype(int)
    return rep, dedup.reset_index(drop=True), full.reset_index(drop=True)


def load_processed(cfg: Cfg, variant: str = "dedup") -> pd.DataFrame:
    p = cfg.data / "processed" / f"mhr_{variant}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing. Run `python scripts/01_audit.py` first.")
    return pd.read_csv(p)


def xy(cfg: Cfg, df: pd.DataFrame, task: str, features: list[str] | None = None):
    feats = features or cfg["uci"]["features"]
    y = df["y3"] if task == "multiclass" else df["y2"]
    return df[feats].astype(float).reset_index(drop=True), y.astype(int).reset_index(drop=True)


# ----------------------------------------------------------------------------- external
def read_any(path: Path, sheet=None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — see README section 'Task C datasets'.")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    if path.suffix.lower() in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def inspect_file(path: Path) -> None:
    if not path.exists():
        print(f"  (missing) {path}")
        return
    if path.suffix.lower() in (".xlsx", ".xls"):
        xl = pd.ExcelFile(path)
        for s in xl.sheet_names:
            d = xl.parse(s)
            print(f"\n  == sheet '{s}': {d.shape[0]} rows x {d.shape[1]} cols")
            _describe(d)
    else:
        d = read_any(path)
        print(f"\n  == {path.name}: {d.shape[0]} rows x {d.shape[1]} cols")
        _describe(d)


def _describe(d: pd.DataFrame) -> None:
    for c in d.columns:
        s = d[c]
        nun = s.nunique(dropna=True)
        ex = s.dropna().unique()[:6]
        print(f"    {str(c)[:40]:40s} dtype={str(s.dtype):8s} missing={s.isna().sum():4d} unique={nun:5d} e.g. {list(ex)}")


def _find_col(df: pd.DataFrame, name: str | None) -> str | None:
    if name is None:
        return None
    if name in df.columns:
        return name
    low = {str(c).strip().lower(): c for c in df.columns}
    if str(name).strip().lower() in low:
        return low[str(name).strip().lower()]
    # long headers: accept a unique prefix (e.g. "First mean arterial blood pressure")
    pref = [c for k, c in low.items() if k.startswith(str(name).strip().lower())]
    if len(pref) == 1:
        return pref[0]
    if len(pref) > 1:
        raise KeyError(f"'{name}' matches several columns {pref} — use a longer name in config.yaml")
    raise KeyError(f"Column '{name}' not in file. Available: {list(df.columns)}")


def load_external(cfg: Cfg, key: str, include_diagnostic: bool = False):
    """Return X (harmonised names), y (0/1), info dict."""
    e = cfg["external"][key]
    df = read_any(cfg.data / e["file"], e.get("sheet"))
    df.columns = [str(c).strip() for c in df.columns]
    if e.get("outcome") is None:
        raise ValueError(f"external.{key}.outcome is null in config.yaml — run --inspect and set it.")
    out_col = _find_col(df, e["outcome"])
    pos = {str(v).strip().lower() for v in e["positive_values"]}
    y = df[out_col].map(lambda v: 1 if str(v).strip().lower() in pos else (np.nan if pd.isna(v) else 0))

    cols = {}
    for std, raw in e["columns"].items():
        c = _find_col(df, raw)
        if c is not None:
            cols[std] = c
    for extra in e.get("extra_features") or []:
        cols[extra] = _find_col(df, extra)
    if include_diagnostic:
        for d in e.get("diagnostic_features") or []:
            cols[d] = _find_col(df, d)
    X = pd.DataFrame({std: pd.to_numeric(df[c], errors="coerce") for std, c in cols.items()})

    info = {"n_raw": len(df), "outcome_col": out_col, "feature_map": cols}
    if "BS" in X:
        unit = e.get("bs_unit", "auto")
        if unit == "mgdl" or (unit == "auto" and X["BS"].median() > 30):
            X["BS"] = X["BS"] / MGDL_PER_MMOL
            info["bs_converted_from_mgdl"] = True

    keep = y.notna()
    X, y = X[keep], y[keep].astype(int)
    info["n_missing_outcome_dropped"] = int((~keep).sum())
    info["n"] = len(X)
    info["n_pos"] = int(y.sum())
    info["missing_per_feature"] = X.isna().sum().to_dict()
    if info["n_pos"] < 10:
        log(f"WARNING {key}: only {info['n_pos']} positive cases — results will be very unstable.")
    return X.reset_index(drop=True), y.reset_index(drop=True), info
