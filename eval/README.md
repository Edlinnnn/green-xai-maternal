# Evaluation for paper 2 (context-aware pregnancy screening)

All reports are synthetic (fictional patients, fictional laboratory). No patient data are used.

| Step | Command (run from the project root) | Output |
|---|---|---|
| 1. Build the report sets | `python eval/make_reports.py --set dev` and `python eval/make_reports.py --set test` | `eval/dev/`, `eval/test/` (40 reports each: text PDF + degraded scan, `ground_truth.csv`) |
| 2. Extraction accuracy (RQ3) | `python eval/eval_extraction.py --set test` | `eval/results/test_extraction_*.csv` |
| 3. Context gate (RQ1) | `python eval/eval_gate.py` | `eval/results/gate_*.csv` |
| 4. Lab rules at the thresholds (RQ2) | `python eval/eval_rules.py` | `eval/results/rules_*.csv` |
| 5. Run time and memory (RQ4) | `python eval/eval_runtime.py` | `eval/results/runtime.csv` |

* The **dev** set (seed 2026) was used while improving the extractor; the **test** set (seed 7) is held out and is the one to report.
* `baseline_report_extract.py` is a frozen copy of the v1.0.0 extractor, so v1 and v2 are compared on the same reports.
* Scanned images need the Tesseract OCR engine; without it only the text PDFs are evaluated.

Extra packages for evaluation: `pip install reportlab numpy pypdfium2 pytesseract`
