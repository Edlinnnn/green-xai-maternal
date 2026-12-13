# Paper 2 figures

Source files for the figures of *Context-Aware Pregnancy Screening: Trimester-Specific
Laboratory Interpretation and Automated Blood-Report Extraction for Low-Resource Maternal Triage*.

- `Fig1.tex` – pipeline diagram (TikZ). Build with `pdflatex Fig1.tex`.
- `fig2.py` – extraction accuracy by layout (Matplotlib). Reads
  `eval/results/test_extraction_summary.csv`, so run `eval/make_reports.py --set test` and
  `eval/eval_extraction.py --set test` first (see `eval/README.md`), then `python paper2/fig2.py`.
