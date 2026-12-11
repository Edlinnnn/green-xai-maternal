"""RQ2: agreement of the lab rules with the published thresholds, especially at the boundaries.

The expected level of every case below was written by hand from the guideline
thresholds (WHO, ATA, ADA, ACOG), independently of gxai/labs.py. Levels:
0 within range, 1 borderline / check, 2 outside range, 3 needs prompt review.

Run from the project root:  python eval/eval_rules.py
Output: eval/results/rules_cases.csv, rules_summary.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gxai.labs import ANALYTES, evaluate, evaluate_all, preeclampsia_check, to_canonical  # noqa: E402

RES = Path(__file__).resolve().parent / "results"

# (analyte, value, unit, trimester, expected level, guideline, what the case tests)
CASES = [
    # Haemoglobin, WHO 2024: <11.0 g/dL (T1, T3), <10.5 (T2); 7.0-9.9 moderate; <7.0 severe
    ("hb", 6.9, "g/dL", 2, 3, "WHO_HB", "severe, just below 7.0"),
    ("hb", 7.0, "g/dL", 2, 2, "WHO_HB", "moderate, at 7.0"),
    ("hb", 9.9, "g/dL", 2, 2, "WHO_HB", "moderate upper edge"),
    ("hb", 10.4, "g/dL", 2, 2, "WHO_HB", "T2 just below 10.5"),
    ("hb", 10.5, "g/dL", 2, 0, "WHO_HB", "T2 at threshold"),
    ("hb", 10.7, "g/dL", 1, 2, "WHO_HB", "same value, T1 threshold 11.0"),
    ("hb", 10.7, "g/dL", 3, 2, "WHO_HB", "same value, T3 threshold 11.0"),
    ("hb", 11.0, "g/dL", 1, 0, "WHO_HB", "T1 at threshold"),
    ("hb", 10.8, "g/dL", None, 2, "WHO_HB", "trimester unknown -> stricter 11.0"),
    ("hb", 104, "g/L", 2, 2, "WHO_HB", "g/L conversion below T2 threshold"),
    ("hb", 105, "g/L", 2, 0, "WHO_HB", "g/L conversion at T2 threshold"),
    # Ferritin, WHO 2020: <15 µg/L
    ("ferritin", 14.9, "ng/mL", 2, 2, "WHO_FERRITIN", "just below 15"),
    ("ferritin", 15, "µg/L", 2, 0, "WHO_FERRITIN", "at 15, µg/L"),
    # Folate, WHO 2015: <4 ng/mL (10 nmol/L)
    ("folate", 3.9, "ng/mL", 2, 2, "WHO_FOLATE", "just below 4"),
    ("folate", 4.0, "ng/mL", 2, 0, "WHO_FOLATE", "at 4"),
    ("folate", 9.0, "nmol/L", 2, 2, "WHO_FOLATE", "nmol/L below 10"),
    ("folate", 10.0, "nmol/L", 2, 0, "WHO_FOLATE", "nmol/L at 10"),
    # Vitamin B12: <150 pmol/L deficient, 150-221 marginal
    ("b12", 202, "pg/mL", 2, 2, "B12", "below 203 pg/mL"),
    ("b12", 203, "pg/mL", 2, 1, "B12", "marginal lower edge"),
    ("b12", 299, "pg/mL", 2, 1, "B12", "marginal upper edge"),
    ("b12", 300, "pg/mL", 2, 0, "B12", "not low"),
    ("b12", 149, "pmol/L", 2, 2, "B12", "pmol/L below 150"),
    ("b12", 150, "pmol/L", 2, 1, "B12", "pmol/L at 150"),
    # TSH, ATA 2017: upper limit 4.0 mIU/L without trimester-specific range
    ("tsh", 0.09, "mIU/L", 1, 1, "ATA_TSH", "suppressed, below 0.1"),
    ("tsh", 0.1, "mIU/L", 2, 0, "ATA_TSH", "at 0.1"),
    ("tsh", 4.0, "µIU/mL", 2, 0, "ATA_TSH", "at upper limit"),
    ("tsh", 4.01, "µIU/mL", 2, 2, "ATA_TSH", "just above 4.0"),
    ("tsh", 10.0, "mIU/L", 2, 2, "ATA_TSH", "at 10"),
    ("tsh", 10.1, "mIU/L", 2, 3, "ATA_TSH", "above 10, prompt review"),
    # HbA1c, ADA: target <6.0%, diabetes range >=6.5%
    ("hba1c", 5.9, "%", 2, 0, "ADA_A1C", "below target"),
    ("hba1c", 6.0, "%", 2, 1, "ADA_A1C", "at target"),
    ("hba1c", 6.4, "%", 2, 1, "ADA_A1C", "above target"),
    ("hba1c", 6.5, "%", 1, 2, "ADA_A1C", "diabetes range"),
    ("hba1c", 41, "mmol/mol", 2, 0, "ADA_A1C", "IFCC 41 = 5.9%"),
    ("hba1c", 42, "mmol/mol", 2, 1, "ADA_A1C", "IFCC 42 = 6.0%"),
    ("hba1c", 48, "mmol/mol", 2, 2, "ADA_A1C", "IFCC 48 = 6.5%"),
    # Platelets, ACOG PB 207/222: <150 thrombocytopenia, <100 severe feature
    ("platelets", 99, "x10^9/L", 3, 2, "ACOG_PLT", "below 100"),
    ("platelets", 100, "x10^9/L", 3, 1, "ACOG_PLT", "at 100"),
    ("platelets", 149, "x10^9/L", 3, 1, "ACOG_PLT", "just below 150"),
    ("platelets", 150, "x10^9/L", 3, 0, "ACOG_PLT", "at 150"),
    ("platelets", 1.49, "lakh/cumm", 3, 1, "ACOG_PLT", "lakh/cumm conversion"),
    ("platelets", 150000, "/cumm", 3, 0, "ACOG_PLT", "/cumm conversion"),
    # Proteinuria, ACOG PB 222: UPCR >=0.3, >=300 mg/24 h, dipstick >=2+
    ("upcr", 0.29, "mg/mg", 3, 0, "ACOG_PE", "just below 0.3"),
    ("upcr", 0.30, "mg/mg", 3, 2, "ACOG_PE", "at 0.3"),
    ("upcr", 30, "mg/mmol", 3, 0, "ACOG_PE", "30 mg/mmol = 0.27 mg/mg"),
    ("upcr", 34, "mg/mmol", 3, 2, "ACOG_PE", "34 mg/mmol = 0.30 mg/mg"),
    ("urine_24h", 299, "mg/24 h", 3, 0, "ACOG_PE", "just below 300 mg"),
    ("urine_24h", 0.3, "g/24 h", 3, 2, "ACOG_PE", "0.3 g = 300 mg"),
    ("dipstick", "Nil", "grade", 3, 0, "ACOG_PE", "negative"),
    ("dipstick", "Trace", "grade", 3, 1, "ACOG_PE", "trace"),
    ("dipstick", "1+", "grade", 3, 1, "ACOG_PE", "1+ below criterion"),
    ("dipstick", "2+", "grade", 3, 2, "ACOG_PE", "2+ meets criterion"),
    ("dipstick", "+++", "grade", 3, 2, "ACOG_PE", "plus-sign notation"),
    # hCG, laboratory convention: <5 negative, 5-24 indeterminate, >=25 positive (patient recorded pregnant)
    ("hcg", 4, "mIU/mL", 1, 1, "HCG", "negative but recorded pregnant -> check"),
    ("hcg", 5, "mIU/mL", 1, 1, "HCG", "indeterminate lower edge"),
    ("hcg", 24, "mIU/mL", 1, 1, "HCG", "indeterminate upper edge"),
    ("hcg", 25, "IU/L", 1, 0, "HCG", "positive"),
]

# (SBP, DBP, GA weeks, lab rows, expected level or None, what the case tests); ACOG PB 222
PE_CASES = [
    (130, 80, 30, [("upcr", 0.5, "mg/mg")], None, "normal BP: no combined flag"),
    (140, 90, 24, [("upcr", 0.41, "mg/mg")], 3, "raised BP + proteinuria after 20 weeks"),
    (145, 92, 30, [("platelets", 95, "x10^9/L")], 3, "raised BP + platelets <100 after 20 weeks"),
    (160, 110, 10, [], 3, "severe-range BP at any gestation"),
    (145, 92, 12, [("upcr", 0.4, "mg/mg")], 2, "raised BP + proteinuria before 20 weeks"),
    (145, 92, 30, [], 1, "raised BP after 20 weeks, no urine protein result"),
    (145, 92, 30, [("dipstick", "1+", "grade")], 1, "raised BP after 20 weeks, dipstick below 2+ only"),
    (145, 92, 30, [("upcr", 0.2, "mg/mg")], None, "raised BP, quantitative protein negative"),
]


def main():
    RES.mkdir(exist_ok=True)
    out, by_src = [], defaultdict(lambda: [0, 0])
    for key, val, unit, tri, exp, src, what in CASES:
        canon = to_canonical(key, val, unit)
        f = evaluate(key, canon, tri, "Pregnant")
        ok = f.level == exp
        by_src[src][0] += ok
        by_src[src][1] += 1
        out.append([ANALYTES[key].name, f"{val} {unit}", tri or "unknown", what, exp, f.level, f.label, ok])
    for sbp, dbp, ga, labs, exp, what in PE_CASES:
        flags = evaluate_all(labs, trimester=None)
        pe = preeclampsia_check(sbp, dbp, ga, flags)
        got = pe.level if pe else None
        ok = got == exp
        by_src["ACOG_PE (combined)"][0] += ok
        by_src["ACOG_PE (combined)"][1] += 1
        out.append(["BP + labs", f"{sbp}/{dbp}", f"{ga} wk", what, exp, got, pe.label if pe else "no flag", ok])
    with open(RES / "rules_cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "input", "trimester_or_GA", "case", "expected_level", "app_level", "app_label", "agree"])
        w.writerows(out)
    total = sum(v[1] for v in by_src.values())
    agree = sum(v[0] for v in by_src.values())
    with open(RES / "rules_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["guideline", "cases", "agree"])
        for s, (a, n) in sorted(by_src.items()):
            w.writerow([s, n, a])
        w.writerow(["TOTAL", total, agree])
    print(f"{agree}/{total} cases agree with the guideline thresholds")
    for r in out:
        if not r[-1]:
            print("DISAGREE:", r)


if __name__ == "__main__":
    main()
