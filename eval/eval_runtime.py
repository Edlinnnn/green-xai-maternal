"""RQ4: run time and memory of the screening steps on the local CPU.

Times each step over the test-set reports (median and 95th percentile of repeated
runs) and records peak Python memory with tracemalloc. Model inference latency is
reported in the first paper and is not repeated here.

Run from the project root:  python eval/eval_runtime.py
Output: eval/results/runtime.csv
"""
from __future__ import annotations

import csv
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gxai.context import PatientContext, check  # noqa: E402
from gxai.labs import evaluate_all  # noqa: E402
from gxai.report_extract import extract_text, ocr_available, parse_text  # noqa: E402

EV = Path(__file__).resolve().parent
RES = EV / "results"
REPEATS = 5


def timed(fn, items, repeats):
    ts = []
    tracemalloc.start()
    for _ in range(repeats):
        for it in items:
            t0 = time.perf_counter()
            fn(it)
            ts.append((time.perf_counter() - t0) * 1000)
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))], peak


def main():
    RES.mkdir(exist_ok=True)
    test = EV / "test" / "reports"
    pdfs = sorted((test / "text").glob("*.pdf"))
    scans = sorted((test / "scan").glob("*.png"))
    if not pdfs:
        sys.exit("Run python eval/make_reports.py --set test first.")
    pdf_bytes = [(p.read_bytes(), p.name) for p in pdfs]
    texts = [extract_text(b, n)[0] for b, n in pdf_bytes]
    parsed = [[(r.key, r.value, r.unit) for r in parse_text(t)] for t in texts]
    steps = [
        ("Context gate", lambda _: check(PatientContext("Female", "Pregnant", 24), hcg=500), range(40), 50),
        ("Read text from PDF", lambda bn: extract_text(*bn), pdf_bytes, REPEATS),
        ("Find lab values in text", parse_text, texts, REPEATS),
        ("Lab rules (all values of one report)", lambda rows: evaluate_all(rows, trimester=2), parsed, 50),
    ]
    if ocr_available():
        scan_bytes = [(p.read_bytes(), p.name) for p in scans]
        steps.insert(2, ("OCR of a scanned page", lambda bn: extract_text(*bn), scan_bytes, 1))
    out = []
    for name, fn, items, rep in steps:
        med, p95, peak = timed(fn, list(items), rep)
        out.append([name, len(list(items)) * rep, round(med, 3), round(p95, 3), round(peak, 2)])
        print(f"{name:40s} median {med:9.3f} ms   p95 {p95:9.3f} ms   peak {peak:6.2f} MB")
    with open(RES / "runtime.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "runs", "median_ms", "p95_ms", "peak_python_MB"])
        w.writerows(out)
        w.writerow([])
        w.writerow(["machine", platform.processor() or platform.machine(), platform.system(), platform.release(),
                    "python " + platform.python_version()])


if __name__ == "__main__":
    main()
