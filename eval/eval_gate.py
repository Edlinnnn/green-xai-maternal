"""RQ1: behaviour of the patient-context gate over every combination of inputs.

The expected decision for each combination comes from a written specification
(below), not from gxai/context.py:
  * Male                          -> blocked (model not applicable)
  * Not pregnant                  -> blocked
  * Pregnancy unknown             -> confirm (no score until pregnancy is confirmed)
  * Pregnant (female/not recorded)-> eligible
Expected notes: hCG positive while recorded not pregnant; hCG negative while recorded
pregnant; gestational age missing; gestational age > 42 weeks; sex not recorded.

Run from the project root:  python eval/eval_gate.py
Output: eval/results/gate_cases.csv, gate_summary.csv
"""
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gxai.context import PREGNANCY_OPTIONS, SEX_OPTIONS, PatientContext, check  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
GA = [None, 8, 20, 34, 45]
HCG = [None, 2, 12, 500]


def expected(sex, preg, ga, hcg):
    if sex == "Male":
        return "blocked", set()
    if preg == "Not pregnant":
        return "blocked", ({"hcg_pos_not_pregnant"} if hcg is not None and hcg >= 25 else set())
    if preg == "Unknown":
        return "confirm", set()
    notes = set()
    if sex == "Not recorded":
        notes.add("sex_not_recorded")
    if hcg is not None and hcg < 5:
        notes.add("hcg_neg_pregnant")
    if ga is None:
        notes.add("ga_missing")
    elif ga > 42:
        notes.add("ga_over_42")
    return "eligible", notes


def got_notes(g, hcg):
    tags = set()
    for n in g.notes:
        low = n.lower()
        if "positive range" in low:
            tags.add("hcg_pos_not_pregnant")
        if "is negative although" in low:
            tags.add("hcg_neg_pregnant")
        if "gestational age is not entered" in low:
            tags.add("ga_missing")
        if "above 42 weeks" in low:
            tags.add("ga_over_42")
        if "sex is not recorded" in low:
            tags.add("sex_not_recorded")
    return tags


def main():
    RES.mkdir(exist_ok=True)
    rows, status_ok, notes_ok = [], 0, 0
    naive_inappropriate = gated_inappropriate = 0
    for sex, preg, ga, hcg in itertools.product(SEX_OPTIONS, PREGNANCY_OPTIONS, GA, HCG):
        g = check(PatientContext(sex, preg, ga), hcg=hcg)
        exp_status, exp_notes = expected(sex, preg, ga, hcg)
        notes = got_notes(g, hcg)
        s_ok, n_ok = g.status == exp_status, notes == exp_notes
        status_ok += s_ok
        notes_ok += n_ok
        if exp_status != "eligible":           # the model should not score this person
            naive_inappropriate += 1           # a model without the gate always scores
            gated_inappropriate += g.can_score
        rows.append([sex, preg, ga if ga is not None else "missing", hcg if hcg is not None else "missing",
                     exp_status, g.status, ";".join(sorted(exp_notes)), ";".join(sorted(notes)), s_ok and n_ok])
    n = len(rows)
    with open(RES / "gate_cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sex", "pregnancy", "ga_weeks", "hcg", "expected_status", "app_status", "expected_notes",
                    "app_notes", "agree"])
        w.writerows(rows)
    summary = {"combinations": n, "status_agree": status_ok, "notes_agree": notes_ok,
               "should_not_score": naive_inappropriate, "scored_without_gate": naive_inappropriate,
               "scored_with_gate": gated_inappropriate,
               "eligible": sum(r[5] == "eligible" for r in rows), "blocked": sum(r[5] == "blocked" for r in rows),
               "confirm": sum(r[5] == "confirm" for r in rows)}
    with open(RES / "gate_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(summary)
    for r in rows:
        if not r[-1]:
            print("DISAGREE:", r)


if __name__ == "__main__":
    main()
