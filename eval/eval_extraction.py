"""RQ3: accuracy of lab-value extraction from text PDFs and scanned images.

For every report, runs the app's own extraction (gxai.report_extract) and compares
each extracted test with ground_truth.csv. A value counts as correct only when the
analyte, number and unit together give the right canonical value.

Both extractor versions are evaluated: v1 (frozen baseline, eval/baseline_report_extract.py) and the
current gxai/report_extract.py (v2). The dev set was used while improving v2; report the test set.

Run from the project root:  python eval/eval_extraction.py --set test
Outputs: eval/results/<set>_extraction_summary.csv, _by_analyte.csv, _errors.csv
"""
from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gxai.labs import ANALYTES, parse_dipstick, to_canonical  # noqa: E402
import argparse  # noqa: E402

import gxai.report_extract as v2  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_report_extract as v1  # noqa: E402

EV = Path(__file__).resolve().parent
RES = EV / "results"
VERSIONS = {"v1": v1, "v2": v2}


def same(key, got, truth) -> bool:
    if got is None:
        return False
    if key == "dipstick":
        return parse_dipstick(got) == parse_dipstick(truth)
    t = float(truth)
    return abs(got - t) <= max(1e-6, 0.002 * abs(t)) or (key == "hba1c" and abs(got - t) <= 0.051)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="test")
    args = ap.parse_args()
    SET = EV / args.set
    RES.mkdir(exist_ok=True)
    gt = defaultdict(dict)
    layout = {}
    for r in csv.DictReader(open(SET / "ground_truth.csv", encoding="utf-8")):
        gt[r["report"]][r["key"]] = r["canonical"] if r["key"] == "dipstick" else float(r["canonical"])
        layout[r["report"]] = r["layout"]
    formats = [("text", "pdf")] + ([("scan", "png")] if v2.ocr_available() else [])
    if not v2.ocr_available():
        print("Tesseract not found: only text PDFs are evaluated.")
    summary, by_an, errors = [], defaultdict(lambda: defaultdict(int)), []
    for (ver, mod), (fmt, ext) in [(v, f) for v in VERSIONS.items() for f in formats]:
        tp = fn = fp = correct = guessed = wrong_flagged = 0
        times = []
        lay = defaultdict(lambda: [0, 0])
        for rid in sorted(gt):
            path = SET / "reports" / fmt / f"{rid}.{ext}"
            t0 = time.perf_counter()
            text, how = mod.extract_text(path.read_bytes(), path.name)
            rows = mod.parse_text(text) if how != "none" else []
            times.append(time.perf_counter() - t0)
            got = {r.key: r for r in rows}
            for key, truth in gt[rid].items():
                b = by_an[(ver, fmt, key)]
                b["n"] += 1
                lay[layout[rid]][1] += 1
                if key not in got:
                    fn += 1
                    errors.append([ver, fmt, rid, key, truth, "", "", "missed", ""])
                    continue
                tp += 1
                b["found"] += 1
                r = got[key]
                guessed += bool(r.note)
                val = to_canonical(key, r.value, r.unit) if key != "dipstick" else r.value
                if same(key, val, truth):
                    correct += 1
                    b["correct"] += 1
                    lay[layout[rid]][0] += 1
                else:
                    wrong_flagged += bool(r.note)
                    errors.append([ver, fmt, rid, key, truth, r.value, r.unit, "wrong value/unit", r.note])
            for key in got:
                if key not in gt[rid]:
                    fp += 1
                    errors.append([ver, fmt, rid, key, "", got[key].value, got[key].unit, "false positive", ""])
        n = tp + fn
        wrong = tp - correct
        summary.append({
            "version": ver, "format": fmt, "reports": len(gt), "values": n,
            "detected": tp, "recall": round(tp / n, 3), "precision": round(tp / (tp + fp), 3) if tp + fp else 0,
            "correct_value": correct, "end_to_end_accuracy": round(correct / n, 3),
            "rows_with_check_note": guessed, "false_positives": fp,
            "wrong_values": wrong, "wrong_values_flagged": wrong_flagged,
            "median_s_per_report": round(sorted(times)[len(times) // 2], 3),
            **{f"acc_{k}": round(v[0] / v[1], 3) for k, v in sorted(lay.items())},
        })
    pre = RES / f"{args.set}_extraction"
    with open(f"{pre}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(f"{pre}_by_analyte.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "format", "analyte", "n", "detected", "correct", "accuracy"])
        for (ver, fmt, key), b in sorted(by_an.items()):
            w.writerow([ver, fmt, ANALYTES[key].name, b["n"], b["found"], b["correct"], round(b["correct"] / b["n"], 3)])
    with open(f"{pre}_errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "format", "report", "analyte", "truth", "extracted_value", "extracted_unit", "error",
                    "note_shown"])
        w.writerows(errors)
    for s in summary:
        print(s)
    print(f"{len(errors)} error rows -> {pre}_errors.csv")


if __name__ == "__main__":
    main()
