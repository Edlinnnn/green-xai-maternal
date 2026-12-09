# Green XAI for Maternal High-Risk Triage: journal-extension code

This code covers the three parts of the journal version:

| Part | Question | Data | Scripts |
|---|---|---|---|
| **A: High-risk triage** | Can a carbon-aware model flag women who need urgent referral, and at what energy cost? Binary High-vs-not is the primary task; the 3-class task is kept for comparison with the conference paper. | UCI Maternal Health Risk (id 863), **de-duplicated** | 01–05, 08, 09 |
| **B: Hypertensive vs glycemic drivers** | Is each High-risk prediction driven mainly by blood pressure, blood glucose, or both? | Same, out-of-fold SHAP | 06, 07 |
| **C: Disease-specific + external** | Do the BP and glucose signals hold up for *confirmed* pre-eclampsia and GDM? Does the Task A model transfer to another cohort? | Cambridge Baby Growth Study (pre-eclampsia), Dryad GDM cohort, Mendeley high-risk cohort | 10 |

---

## 1. Setup (one time)

You need Python **3.11**. It is tested with 3.11; 3.10 and 3.12 also work. Python 3.13 cannot build `lime`.

**Windows (PowerShell)**, run inside the project folder:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Check the installation on synthetic data** (about 5–10 min). This only tests the code. The synthetic numbers are meaningless; never report them.
```bash
python scripts/00_download.py --synthetic
python run_all.py --config config_demo.yaml --fast
```

---

## 2. Get the data

```bash
python scripts/00_download.py
```
This downloads UCI 863 to `data/raw/maternal_health_risk.csv` and prints the manual-download links for Task C.

The Task C files need a browser click. Save them under `data/external/` with these exact names:

| File to save | Source | What it gives you |
|---|---|---|
| `maternal_highrisk_mendeley.csv` | Mendeley Data, *Maternal Health and High-Risk Pregnancy Dataset* (Chayan, 2024), doi:10.17632/8k9pvpmykk.1 | External validation of the Task A high-risk model |
| `cbgs_menarche_bp.xlsx` | Cambridge Apollo repository, *Dataset for the paper "Age at Menarche and Blood Pressure in Pregnancy"* (Petry & Hughes), https://www.repository.cam.ac.uk/handle/1810/288081 | About 440 women with antenatal BP at four time points, fasting glucose (~28 wk), and pre-eclampsia diagnoses from hospital notes |
| `dryad_gdm.csv` | Dryad, Liang et al. 2024, doi:10.5061/dryad.rv15dv4g6 (`Row_Data_for_the_Association_of_Functional_Polymorphisms_and_GDM.csv`) | Confirmed GDM vs controls with SBP, DBP, HbA1c, lipids, and OGTT values |

Then **inspect the columns and set the mapping**:
```bash
python scripts/10_external.py --inspect
```
Open `config.yaml` → `external:` and fill in each `columns:` entry, `outcome:` and `positive_values:` using the exact column names that `--inspect` printed. Any feature you leave `null` is simply not used.

Rules for choosing columns (reviewers will check these):
- **Pre-eclampsia:** use the **earliest** BP time point as the features. Never use "gestational hypertension" as the outcome when BP is a feature, because it is defined from those same readings.
- **GDM:** the OGTT columns (`FPG`, `1hPG`, `2hPG`) define the diagnosis. They are excluded by default. The script also runs a "with diagnostic" model only to show how much that circularity inflates performance.
- **Mendeley high-risk:** its label is partly derived from abnormal BP. Report this as a caveat.

---

## 3. Run

Run everything:
```bash
python run_all.py                   # full journal settings
python run_all.py --fast            # quick sanity run on the real data first (recommended)
python run_all.py --from 06         # resume from a step
```

Or run the steps one at a time:

| Step | Command | What it does |
|---|---|---|
| 01 | `python scripts/01_audit.py` | Duplicates, label conflicts, implausible values (`HeartRate = 7`), unit check (BodyTemp is °F). Writes the `dedup` and `full` datasets. |
| 02 | `python scripts/02_benchmark_cv.py` | 5×5 repeated **nested** CV for 9 models × 2 tasks × 2 variants. Optuna tuning inside each outer training fold, SMOTE and scaling inside folds only. Measures energy per split (tuning, training, inference). Checkpoints after every model. |
| 03 | `python scripts/03_stats.py` | Mean ± 95% CI, Friedman + Nemenyi critical-difference plot, Nadeau–Bengio corrected t-tests (Holm), DeLong (AUC), McNemar, and the **duplicates-vs-dedup inflation table** |
| 04 | `python scripts/04_green.py` | 30 repeated energy measurements, CO₂ under several grids, EEI variants (training, lifecycle, damped), Pareto front, accuracy–carbon weight sweep, corrected rank-sum |
| 05 | `python scripts/05_holdout_final.py` | Stratified hold-out models for XAI, confusion matrices, ROC/PR, calibration, **decision-curve analysis**; picks the selected model |
| 06 | `python scripts/06_explain.py` | SHAP for every model + Kendall's W concordance, SHAP–LIME agreement, LIME stability, **DiCE counterfactuals** for High-risk women |
| 07 | `python scripts/07_phenotypes.py` | **Task B:** out-of-fold SHAP → glycemic / hypertensive / mixed / other-driven phenotypes, k-means check (ARI), clinical-flag cross-tabs, SHAP interactions, dependence plots |
| 08 | `python scripts/08_fairness.py` | Fairlearn: sensitivity, specificity, PPV per age group (<20, 20–34, ≥35), equalized-odds and demographic-parity gaps, bootstrap CIs |
| 09 | `python scripts/09_robustness_deploy.py` | Sensor-noise robustness curves; model size, latency, throughput, peak memory |
| 10 | `python scripts/10_external.py` | **Task C:** external validation (C0), pre-eclampsia (C1), GDM (C2) |
| 11 | `python scripts/11_make_tables.py` | LaTeX tables (`tables/*.tex`) + `tables/RESULTS_OVERVIEW.md` |

Useful flags: `--models rf xgb`, `--task binary`, `--variant dedup`, `--overwrite` (step 02); `--skip-runs` (step 04); `--only gdm` (step 10).

**Runtime:** most of the time goes to step 02. Each model is tuned from scratch inside each of the 25 outer splits, for 2 tasks; the duplicate variant runs only the 4 conference models. With the default settings expect several hours (roughly 4–8 h on a Ryzen 7 laptop), so **run it overnight**. Step 02 saves a checkpoint after every model: if you stop it, re-running the same command skips what is done. To shorten it, lower `cv.optuna_trials` / `cv.outer_repeats`, or drop `cat`, `ebm` or `mlp` from `models`. **Close other apps and keep the laptop on mains power (same power plan) during steps 02 and 04**, because background load and power-saving modes change the measured energy.

A full `--fast` run of all steps on the synthetic data takes about 8 minutes.

---

## 4. Where each output goes in the paper

| Paper section | Files |
|---|---|
| Data & leakage audit | `results/audit_report.json`, `tables/t01_audit.tex`, `figures/fig_audit_*` |
| Why the conference numbers drop | `results/leakage_inflation.csv`, `tables/t02_leakage.tex` |
| Task A predictive results | `tables/t03_cv_binary.tex`, `t03_cv_multiclass.tex`, `t03b_*_ci.tex`, `figures/fig_cd_dedup_*` |
| Calibration & clinical utility | `figures/fig_calibration_binary`, `fig_dca_binary`, `fig_roc_pr_binary` |
| Green AI | `tables/t04_green_*.tex`, `results/grid_scenarios_*`, `figures/fig_pareto_*`, `fig_weight_sweep_*`, `fig_emissions_box_*` |
| XAI | `figures/fig_shap_heatmap_*`, `fig_shap_beeswarm_selected`, `fig_shap_lime_agreement`, `results/shap_concordance.json`, `results/lime_stability.csv`, `results/dice_*.csv` |
| Task B phenotypes | `tables/t05_phenotypes.tex`, `results/phenotype_stats.json`, `figures/fig_phenotype_*`, `fig_shap_dependence_BS_SBP`, `fig_shap_interaction_heatmap` |
| Fairness | `tables/t07_fairness.tex`, `figures/fig_fairness_sensitivity` |
| Deployment | `tables/t08_deployment.tex`, `figures/fig_robustness_*` |
| Task C | `tables/t09_external.tex`, `results/external_*` |

---

## 5. Methodological notes to state in the paper

1. **Duplicates.** The raw UCI file contains many exact repeats of the same record. With random splits, a copy of a test record is often in the training set, which inflates every score. All primary results use the de-duplicated data. The `full` variant exists only for the comparison table.
2. **Body temperature is in °F** in the UCI file (values 98–103), not °C as the conference paper states. Two `HeartRate = 7` rows are physiologically impossible and are removed.
3. **Energy → CO₂.** The code records energy (kWh) and multiplies by grid intensity itself. This makes the 820 g/kWh assumption explicit and lets you re-express it for other grids. EEI *rankings* do not change with the grid, because the factor multiplies every model equally; only absolute footprints change. Verify every grid value in `config.yaml` (except the conference paper's 820) against a citable source before quoting it.
4. **What CodeCarbon measures on your laptop.** On Windows with an AMD CPU, CodeCarbon usually *estimates* CPU power from a TDP table rather than reading a hardware counter. It also tracks the NVIDIA GPU if `pynvml` can see it, and RAM by a constant. Report the backend and the hardware. Treat absolute values as estimates; the comparisons between models are what matter.
5. **Amortised timing.** Fits shorter than `min_measure_seconds` are repeated and divided, because single sub-second fits fall inside the measurement noise.
6. **Lifecycle EEI** = performance ÷ (tuning + training + one year of inference at `deployment_screenings_per_year`). This is the deployment-relevant version; the conference EEI ignores both tuning and inference.
7. **Rank-sum.** The corrected version uses two predictive criteria plus one carbon criterion. The conference paper's version counted carbon twice (EEI and CO₂).
8. **SHAP scales.** TreeExplainer attributions are in model-output units: log-odds for XGBoost, LightGBM and CatBoost, probability for RF and DT. The model-agnostic explainer used for LR, SVM, EBM and MLP is in probability units. Compare models with the *normalised* shares (`norm_*` columns), not raw magnitudes.
9. **Phenotypes are explanations, not diagnoses.** The clinical thresholds (SBP ≥ 140 / DBP ≥ 90; BS ≥ 7.8 mmol/L) are used only to *interpret* the phenotypes. The UCI "BS" field has no stated measurement timing, so do not call it fasting glucose.
10. **Small external cohorts.** Pre-eclampsia cases in the Cambridge file are likely few. The script automatically switches to class weights and fewer folds, and always reports 95% CIs. Present C1 as supporting evidence, not as a definitive pre-eclampsia model.

---

## 6. Folder map
```
config.yaml           all settings (edit this, not the code)
run_all.py            runs steps 01–11
gxai/                 library: data, models, nested CV, energy, metrics, explain, plots,
                      context (pregnancy gate), labs (pregnancy thresholds), report_extract (report reading)
app.py                Streamlit screening app (section 8)
tests/                pytest tests for the app's pregnancy and lab modules
samples/              synthetic blood report for trying the app
scripts/00–11         one script per analysis step
data/raw, data/external, data/processed
results/  figures/  models/  tables/      created on the first run
```

## 7. Dataset citations
- *Maternal Health Risk* [Dataset] (2020/2023). UCI Machine Learning Repository, id 863. https://archive.ics.uci.edu/dataset/863. Copy the exact author list and DOI from the page's "Cite" box; the conference paper's reference [2] needs checking against it.
- Chayan, A. R. (2024). *Maternal Health and High-Risk Pregnancy Dataset*. Mendeley Data, V1. doi:10.17632/8k9pvpmykk.1
- Petry, C. J., & Hughes, I. Dataset for "Age at Menarche and Blood Pressure in Pregnancy". Apollo, University of Cambridge. Paper: Petry et al., *Pregnancy Hypertension* 15 (2019) 134–140, doi:10.1016/j.preghy.2019.01.004
- Liang, Q. et al. (2024). Data from: Genetic susceptibility, Mendelian randomization and nomogram model construction of gestational diabetes mellitus. Dryad. doi:10.5061/dryad.rv15dv4g6

Read each dataset's licence and terms on its landing page before publishing.

## 8. Screening app: pregnancy context and blood-report checks
`app.py` (Streamlit) adds a pregnancy-aware layer on top of the triage model.

**Patient context (sidebar).** Sex, pregnancy status and gestational age are entered first. The triage model,
its explanations and the what-if explorer are shown only for people recorded as **pregnant**, because the model was
trained only on pregnant women. Male, not-pregnant and unknown-status records get an explanation instead of a risk.
Gestational age gives the trimester used by the lab checks (ACOG convention: <14, 14–27, ≥28 weeks).

**Pregnancy & labs tab.** Upload a blood report (text-based PDF, TXT, or a photo/scan if OCR is installed):
1. Known tests are read from the report (`gxai/report_extract.py`).
2. The values appear in an editable table; the user corrects them and ticks *"I have checked every value…"*.
   Nothing is used before this confirmation.
3. Each value is compared with published pregnancy thresholds (`gxai/labs.py`): haemoglobin (WHO 2024,
   trimester-specific), ferritin (WHO 2020), folate (WHO 2015), vitamin B12, TSH (ATA 2017), HbA1c (ADA),
   platelets and urine protein (ACOG), and beta-hCG (consistency with the recorded pregnancy status).
   Raised blood pressure after 20 weeks is combined with urine protein and platelets to show features of pre-eclampsia.

The lab checks are informational. They are **not** model inputs and they do not change the triage result.
Batch screening accepts an optional `Pregnant` column (yes/no); other rows are not scored.

```
pip install streamlit plotly pypdf            # pypdf reads text-based PDF reports
streamlit run app.py
python -m pytest tests -q                      # 51 tests for the context gate, lab rules and extraction
```
`samples/sample_blood_report.pdf` is a synthetic report (invented values) for trying the upload.

**Optional OCR for photos and scanned PDFs:** install Tesseract (Windows installer from the UB Mannheim build,
then add `C:\Program Files\Tesseract-OCR` to PATH) and `pip install pytesseract pypdfium2`. Without it, text-based
PDFs still work and values can be typed into the table.
