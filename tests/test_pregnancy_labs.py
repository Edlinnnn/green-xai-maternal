"""Tests for the pregnancy context gate, lab rules and report extraction.

Run from the project root:  python -m pytest tests -q
"""
import pytest

from gxai.context import PatientContext, check, trimester
from gxai.labs import evaluate, evaluate_all, preeclampsia_check, to_canonical
from gxai.report_extract import guess_unit, parse_text


# ---------------------------------------------------------------- context gate
@pytest.mark.parametrize("ga,tri", [(None, None), (0, None), (8, 1), (13.9, 1), (14, 2), (27.9, 2), (28, 3), (40, 3)])
def test_trimester(ga, tri):
    assert trimester(ga) == tri


def test_gate_male_blocked():
    assert check(PatientContext("Male", "Unknown")).status == "blocked"


def test_gate_not_pregnant_blocked_and_hcg_note():
    g = check(PatientContext("Female", "Not pregnant"), hcg=500)
    assert g.status == "blocked" and any("positive" in n for n in g.notes)


@pytest.mark.parametrize("hcg,word", [(None, "unknown"), (2, "negative"), (12, "indeterminate"), (300, "positive")])
def test_gate_unknown_needs_confirmation(hcg, word):
    g = check(PatientContext("Female", "Unknown"), hcg=hcg)
    assert g.status == "confirm" and not g.can_score and word in g.message.lower()


def test_gate_pregnant_eligible_with_notes():
    g = check(PatientContext("Female", "Pregnant", None), hcg=1)
    assert g.can_score
    assert any("Gestational age" in n for n in g.notes) and any("negative" in n for n in g.notes)


# ---------------------------------------------------------------- lab rules
@pytest.mark.parametrize("hb,tri,level", [(10.7, 2, 0), (10.7, 1, 2), (10.7, 3, 2), (10.7, None, 2),
                                          (9.5, 2, 2), (6.5, 2, 3), (11.0, 1, 0)])
def test_haemoglobin_trimester_thresholds(hb, tri, level):
    assert evaluate("hb", hb, tri).level == level


def test_unit_conversions():
    assert to_canonical("hb", 105, "g/L") == pytest.approx(10.5)
    assert to_canonical("folate", 10, "nmol/L") == pytest.approx(4.41, abs=0.01)
    assert to_canonical("b12", 150, "pmol/L") == pytest.approx(203, abs=1)
    assert to_canonical("hba1c", 42, "mmol/mol") == 6.0          # boundary: counts as above the <6% target
    assert to_canonical("hba1c", 48, "mmol/mol") == 6.5          # boundary: diabetes range
    assert to_canonical("platelets", 1.5, "lakh/cumm") == pytest.approx(150)
    assert to_canonical("platelets", 150000, "/cumm") == pytest.approx(150)
    assert to_canonical("dipstick", "2+", "grade") == 2
    assert to_canonical("hb", "abc", "g/dL") is None
    assert to_canonical("hb", 10, "mg/dL") is None


@pytest.mark.parametrize("key,val,level", [
    ("ferritin", 12, 2), ("ferritin", 40, 0), ("folate", 3.5, 2), ("folate", 6, 0),
    ("b12", 180, 2), ("b12", 250, 1), ("b12", 400, 0), ("tsh", 4.5, 2), ("tsh", 12, 3), ("tsh", 0.05, 1),
    ("tsh", 2.0, 0), ("hba1c", 6.6, 2), ("hba1c", 6.2, 1), ("hba1c", 5.4, 0), ("platelets", 90, 2),
    ("platelets", 130, 1), ("platelets", 250, 0), ("upcr", 0.35, 2), ("upcr", 0.1, 0),
    ("urine_24h", 320, 2), ("dipstick", 2, 2), ("dipstick", 0.5, 1), ("dipstick", 0, 0)])
def test_lab_levels(key, val, level):
    assert evaluate(key, val, 2).level == level


def test_hcg_consistency():
    assert evaluate("hcg", 2, None, "Pregnant").level == 1
    assert evaluate("hcg", 5000, None, "Not pregnant").level == 1
    assert evaluate("hcg", 5000, None, "Pregnant").level == 0


def test_preeclampsia_combination():
    flags = evaluate_all([("upcr", 0.4, "mg/mg"), ("platelets", 180, "x10^9/L")], 3)
    assert preeclampsia_check(150, 95, 32, flags).level == 3          # BP + proteinuria after 20 weeks
    assert preeclampsia_check(120, 80, 32, flags) is None             # normal BP: no combined flag
    assert preeclampsia_check(165, 112, 10, []).level == 3            # severe-range BP
    assert preeclampsia_check(145, 92, 30, []).level == 1             # raised BP, no urine test entered
    trace = evaluate_all([("dipstick", "trace", "grade")], 3)
    assert preeclampsia_check(145, 92, 30, trace).level == 1          # dipstick below 2+ only: ask for a PCR


def test_display_values():
    assert evaluate("hb", 10.2, 2).shown_value == "10.2"
    assert evaluate("hcg", 48210, 2).shown_value == "48,210"
    assert evaluate("platelets", 132, 2).shown_value == "132"
    assert evaluate("tsh", 2.1, 2).shown_value == "2.1"


# ---------------------------------------------------------------- extraction
REPORT = """Haemoglobin (Photometry) 10.2 g/dL 12.0 - 15.0
Mean Corpuscular Haemoglobin (MCH) 27.1 pg 27-32
Platelet Count 2,10,000 /cumm 150000-450000
Mean Platelet Volume (MPV) 10.4 fL
Serum Ferritin 11.4 ng/mL 13 - 150
Vitamin B12 245 pg/mL 211-911
TSH (Ultrasensitive) 4.62 uIU/mL 0.27-4.2
Glycated Haemoglobin (HbA1c) 6.1 %
Beta HCG 48,210 mIU/mL
Albumin : Trace
COVID RT-PCR Negative
"""


def test_parse_report():
    rows = {r.key: r for r in parse_text(REPORT)}
    assert rows["hb"].value == "10.2" and rows["hb"].unit == "g/dL"
    assert rows["platelets"].value == "210000" and rows["platelets"].unit == "/cumm"
    assert rows["ferritin"].value == "11.4"
    assert rows["b12"].value == "245" and rows["b12"].unit == "pg/mL"
    assert rows["tsh"].value == "4.62" and rows["tsh"].unit == "µIU/mL"
    assert rows["hba1c"].value == "6.1" and rows["hba1c"].unit == "%"
    assert rows["hcg"].value == "48210"
    assert rows["dipstick"].value == "trace"
    assert "upcr" not in rows                      # RT-PCR must not be read as a protein/creatinine ratio
    assert len(rows) == 8                          # MCH and MPV lines are not mistaken for Hb / platelets


def test_unit_guess_flags_uncertainty():
    assert guess_unit("hb", 105, "") == ("g/L", "unit guessed from value")
    assert guess_unit("platelets", 1.8, "") == ("lakh/cumm", "unit guessed from value")
    assert "please check" in guess_unit("b12", 300, "")[1]


# ---------------------------------------------------------------- extraction v2 (table layouts, OCR errors)
def test_value_on_following_lines_is_found():
    rows = {r.key: r for r in parse_text("Test\nResult\nUnit\nTSH\n8.63\nmIU/L\nUPCR\n0.25\nmg/mg")}
    assert rows["tsh"].value == "8.63" and rows["tsh"].unit == "mIU/L"
    assert rows["upcr"].value == "0.25"


@pytest.mark.parametrize("line,key,unit", [
    ("AIC 5.1% (Ref: 4.0 - 5.6)", "hba1c", "%"),
    ("TotalhCG 69,742 mlU/mL", "hcg", "mIU/mL"),
    ("Platelet Count : 346 x1043/uL", "platelets", "x10^3/µL"),
    ("TSH (Ultrasensitive) : 5.64 ulU/mL", "tsh", "µIU/mL"),
    ("Glycated Haemoglobin (HbA1c) : 46 mmol/mo!", "hba1c", "mmol/mol"),
])
def test_common_ocr_errors_are_tolerated(line, key, unit):
    rows = {r.key: r for r in parse_text(line)}
    assert key in rows and rows[key].unit == unit


def test_implausible_value_is_flagged():
    r = parse_text("Hemoglobin 73 g/dL")[0]
    assert "plausible" in r.note
