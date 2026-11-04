"""Step 01 — data audit (duplicates, label conflicts, implausible values, units) + processed files.

  python scripts/01_audit.py
Outputs: data/processed/mhr_dedup.csv, mhr_full.csv, results/audit_report.json, figures/fig_audit_*.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from gxai.config import base_parser, load_config, log  # noqa: E402
from gxai.data import audit_uci, load_uci_raw  # noqa: E402
from gxai.plots import save  # noqa: E402


def main(cfg):
    raw = load_uci_raw(cfg)
    rep, dedup, full = audit_uci(cfg, raw)
    out = cfg.data / "processed"
    out.mkdir(parents=True, exist_ok=True)
    dedup.to_csv(out / "mhr_dedup.csv", index=False)
    full.to_csv(out / "mhr_full.csv", index=False)
    (cfg.results / "audit_report.json").write_text(json.dumps(rep, indent=2, default=str))

    log(f"raw rows: {rep['n_raw']}  | exact duplicate rows: {rep['exact_duplicate_rows']} "
        f"({rep['exact_duplicate_rows'] / rep['n_raw']:.1%})")
    log(f"duplicates by class: {rep['exact_duplicates_by_class']}")
    log(f"rows in feature-identical groups with conflicting labels: {rep['rows_in_conflicting_groups']}")
    log(f"implausible values: { {k: v for k, v in rep['implausible'].items() if v['n']} }")
    log(f"BodyTemp unit inferred: {rep['bodytemp_unit_check']['unit_inferred']} "
        f"(range {rep['bodytemp_unit_check']['min']}-{rep['bodytemp_unit_check']['max']})")
    log(f"FINAL  full={len(full)}  dedup={len(dedup)}  dedup classes={rep['class_counts_dedup']}")

    # class distribution before / after
    order = ["low risk", "mid risk", "high risk"]
    tab = pd.DataFrame({"All rows": full[cfg["uci"]["target"]].value_counts(),
                        "Unique rows": dedup[cfg["uci"]["target"]].value_counts()}).reindex(order)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    tab.plot.bar(ax=ax, color=["#9db4c0", "#2a6f97"], rot=0)
    ax.set_ylabel("Records")
    ax.set_title("Class distribution before/after de-duplication")
    save(fig, cfg.figures, "fig_audit_class_distribution")

    # duplication multiplicity
    mult = raw.groupby(cfg["uci"]["features"] + [cfg["uci"]["target"]]).size()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    mult.value_counts().sort_index().plot.bar(ax=ax, color="#e07a5f", rot=0)
    ax.set_xlabel("Copies of the same record")
    ax.set_ylabel("Unique records")
    ax.set_title("Record multiplicity in the raw UCI file")
    save(fig, cfg.figures, "fig_audit_multiplicity")


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    main(load_config(a.config, a.fast))
