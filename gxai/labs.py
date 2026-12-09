"""Rule-based checks of pregnancy-relevant laboratory values.

Each value is converted to one canonical unit and compared with published
pregnancy thresholds (trimester-specific where a guideline gives them). The
checks are informational: they are NOT inputs to the triage model and they do
not make a diagnosis. Every flag names the source of its threshold.

Levels: 0 within range, 1 borderline / check, 2 outside range, 3 needs prompt review.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .context import HCG_NEGATIVE_BELOW, HCG_POSITIVE_FROM

# ---------------------------------------------------------------- sources
SOURCES = {
    "WHO_HB": "WHO (2024). Guideline on haemoglobin cutoffs to define anaemia in individuals and populations. "
              "Pregnancy: <110 g/L in the 1st and 3rd trimesters, <105 g/L in the 2nd; severe <70 g/L.",
    "WHO_FERRITIN": "WHO (2020). Guideline on use of ferritin concentrations to assess iron status. "
                    "Iron deficiency in apparently healthy women: ferritin <15 µg/L.",
    "WHO_FOLATE": "WHO (2015). Serum and red blood cell folate concentrations for assessing folate status. "
                  "Deficiency: serum folate <4 ng/mL (10 nmol/L); <3 ng/mL (6.8 nmol/L) by the anaemia criterion.",
    "B12": "WHO technical consultation on folate and vitamin B12 deficiencies (de Benoist, 2008). "
           "Deficiency: serum B12 <150 pmol/L (~203 pg/mL); 150-221 pmol/L is often reported as marginal.",
    "ATA_TSH": "Alexander et al. (2017). Guidelines of the American Thyroid Association for thyroid disease during "
               "pregnancy. Thyroid 27:315-389. Upper TSH limit 4.0 mIU/L when no trimester-specific range is available.",
    "ADA_A1C": "American Diabetes Association. Standards of Care in Diabetes, section 15 (Management of diabetes in "
               "pregnancy). A1C target in pregnancy <6% (42 mmol/mol); >=6.5% (48 mmol/mol) is in the diabetes range.",
    "ACOG_PLT": "ACOG Practice Bulletin 207 (2019). Thrombocytopenia in pregnancy. Thrombocytopenia: platelets "
                "<150 x10^9/L; <100 x10^9/L is also a severe feature of pre-eclampsia (ACOG Practice Bulletin 222).",
    "ACOG_PE": "ACOG Practice Bulletin 222 (2020). Gestational hypertension and preeclampsia. Proteinuria: "
               ">=300 mg/24 h, protein/creatinine ratio >=0.3, or dipstick 2+ (only if quantitative tests are unavailable).",
    "HCG": "Common laboratory convention for serum hCG: <5 mIU/mL negative, 5-24 mIU/mL indeterminate, "
           ">=25 mIU/mL positive.",
}


# ---------------------------------------------------------------- analytes
@dataclass(frozen=True)
class Analyte:
    key: str
    name: str
    unit: str                      # canonical unit
    units: dict                    # accepted unit -> factor to canonical (value * factor)
    categorical: bool = False


DIPSTICK = {"negative": 0.0, "nil": 0.0, "neg": 0.0, "absent": 0.0, "trace": 0.5,
            "1+": 1.0, "+": 1.0, "2+": 2.0, "++": 2.0, "3+": 3.0, "+++": 3.0, "4+": 4.0, "++++": 4.0}
DIPSTICK_LABEL = {0.0: "Negative", 0.5: "Trace", 1.0: "1+", 2.0: "2+", 3.0: "3+", 4.0: "4+"}

ANALYTES = {
    "hb": Analyte("hb", "Haemoglobin", "g/dL", {"g/dL": 1.0, "g/L": 0.1, "mmol/L": 1.611}),
    "ferritin": Analyte("ferritin", "Ferritin", "ng/mL", {"ng/mL": 1.0, "µg/L": 1.0, "ug/L": 1.0}),
    "folate": Analyte("folate", "Folate (serum)", "ng/mL", {"ng/mL": 1.0, "µg/L": 1.0, "nmol/L": 1 / 2.266}),
    "b12": Analyte("b12", "Vitamin B12", "pg/mL", {"pg/mL": 1.0, "ng/L": 1.0, "pmol/L": 1.355}),
    "tsh": Analyte("tsh", "TSH", "mIU/L", {"mIU/L": 1.0, "µIU/mL": 1.0, "uIU/mL": 1.0, "mU/L": 1.0}),
    "hba1c": Analyte("hba1c", "HbA1c", "%", {"%": 1.0, "mmol/mol": None}),          # non-linear, see to_canonical
    "platelets": Analyte("platelets", "Platelet count", "x10^9/L",
                         {"x10^9/L": 1.0, "x10^3/µL": 1.0, "x10^3/uL": 1.0, "/µL": 0.001, "/cumm": 0.001,
                          "lakh/cumm": 100.0}),
    "upcr": Analyte("upcr", "Urine protein/creatinine ratio", "mg/mg",
                    {"mg/mg": 1.0, "g/g": 1.0, "mg/mmol": 1 / 113.12}),
    "urine_24h": Analyte("urine_24h", "Urine protein, 24 h", "mg/24 h", {"mg/24 h": 1.0, "g/24 h": 1000.0}),
    "dipstick": Analyte("dipstick", "Urine protein (dipstick)", "grade", {"grade": 1.0}, categorical=True),
    "hcg": Analyte("hcg", "Beta-hCG (serum)", "mIU/mL", {"mIU/mL": 1.0, "IU/L": 1.0}),
}
ORDER = ["hcg", "hb", "ferritin", "folate", "b12", "tsh", "hba1c", "platelets", "upcr", "urine_24h", "dipstick"]
NAME_TO_KEY = {a.name: k for k, a in ANALYTES.items()}


def parse_dipstick(v) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return DIPSTICK.get(str(v).strip().lower().replace(" ", ""))


def to_canonical(key: str, value, unit: str) -> Optional[float]:
    """Convert a value to the analyte's canonical unit. Returns None if it cannot."""
    a = ANALYTES[key]
    if a.categorical:
        return parse_dipstick(value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if key == "hba1c" and unit == "mmol/mol":
        return round(v / 10.929 + 2.15, 1)             # IFCC -> NGSP (%), reported to one decimal like lab reports
    f = a.units.get(unit)
    return None if f is None else v * f


# ---------------------------------------------------------------- results
@dataclass
class LabFlag:
    key: str
    name: str
    value: Optional[float]         # canonical
    unit: str
    level: int                     # 0-3
    label: str
    message: str
    source: str

    @property
    def shown_value(self) -> str:
        if self.value is None:
            return "–"
        if self.key == "dipstick":
            return DIPSTICK_LABEL.get(self.value, f"{self.value:g}")
        v = self.value
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.2f}".rstrip("0").rstrip(".")


def _f(key, v, level, label, msg, src):
    a = ANALYTES[key]
    return LabFlag(key, a.name, v, a.unit, level, label, msg, src)


def evaluate(key: str, value: Optional[float], trimester: Optional[int] = None,
             pregnancy: str = "Pregnant") -> LabFlag:
    """Flag one canonical value. trimester: 1-3 or None (unknown)."""
    if value is None:
        return _f(key, None, 1, "Check value", "The value or unit could not be read. Please correct it.", "")

    if key == "hb":
        thr = 10.5 if trimester == 2 else 11.0
        tri = f"trimester {trimester}" if trimester else "pregnancy (trimester unknown, 11.0 used)"
        if value < 7.0:
            return _f(key, value, 3, "Severe anaemia", "Below 7.0 g/dL. Needs prompt clinical review.", "WHO_HB")
        if value < 10.0:
            return _f(key, value, 2, "Moderate anaemia", f"7.0–9.9 g/dL (threshold {thr} g/dL for {tri}).", "WHO_HB")
        if value < thr:
            return _f(key, value, 2, "Mild anaemia", f"Below the {thr} g/dL threshold for {tri}.", "WHO_HB")
        return _f(key, value, 0, "Normal", f"At or above the {thr} g/dL threshold for {tri}.", "WHO_HB")

    if key == "ferritin":
        if value < 15:
            return _f(key, value, 2, "Low (iron deficiency)", "Below 15 µg/L, the WHO cut-off for iron deficiency.",
                      "WHO_FERRITIN")
        return _f(key, value, 0, "Not low",
                  "At or above 15 µg/L. Ferritin rises with infection or inflammation, so a normal value does not "
                  "fully exclude iron deficiency.", "WHO_FERRITIN")

    if key == "folate":
        if value < 4:
            return _f(key, value, 2, "Low (deficiency)", "Below 4 ng/mL (10 nmol/L), the WHO deficiency cut-off.",
                      "WHO_FOLATE")
        return _f(key, value, 0, "Not low", "At or above 4 ng/mL (10 nmol/L).", "WHO_FOLATE")

    if key == "b12":
        if value < 203:
            return _f(key, value, 2, "Low (deficiency)", "Below ~203 pg/mL (150 pmol/L). B12 also falls during "
                      "normal pregnancy, so interpret with the clinician.", "B12")
        if value < 300:
            return _f(key, value, 1, "Borderline", "Between ~203 and ~300 pg/mL (150–221 pmol/L), often reported as "
                      "marginal.", "B12")
        return _f(key, value, 0, "Not low", "At or above ~300 pg/mL (221 pmol/L).", "B12")

    if key == "tsh":
        if value > 10:
            return _f(key, value, 3, "High", "Above 10 mIU/L. Needs prompt review of thyroid function.", "ATA_TSH")
        if value > 4.0:
            return _f(key, value, 2, "High", "Above 4.0 mIU/L, the upper limit used in pregnancy when no "
                      "trimester-specific range is available. Check free T4 and TPO antibodies with the clinician.",
                      "ATA_TSH")
        if value < 0.1:
            note = (" In the first trimester, hCG commonly lowers TSH." if trimester == 1 else "")
            return _f(key, value, 1, "Low", "Below 0.1 mIU/L. Check free T4 with the clinician." + note, "ATA_TSH")
        return _f(key, value, 0, "Within range", "Between 0.1 and 4.0 mIU/L. If TPO antibodies are positive, values "
                  "above 2.5 mIU/L may still be relevant.", "ATA_TSH")

    if key == "hba1c":
        if value >= 6.5:
            return _f(key, value, 2, "Diabetes range", "6.5% (48 mmol/mol) or above. Early in pregnancy this "
                      "suggests diabetes that predates the pregnancy and needs confirmation.", "ADA_A1C")
        if value >= 6.0:
            return _f(key, value, 1, "Above target", "Above the pregnancy target of <6% (42 mmol/mol).", "ADA_A1C")
        return _f(key, value, 0, "Within target", "Below 6% (42 mmol/mol).", "ADA_A1C")

    if key == "platelets":
        if value < 100:
            return _f(key, value, 2, "Low", "Below 100 x10^9/L. Needs evaluation; this is also a severe feature of "
                      "pre-eclampsia when blood pressure is raised.", "ACOG_PLT")
        if value < 150:
            return _f(key, value, 1, "Mildly low", "100–149 x10^9/L. Mild gestational thrombocytopenia is common; "
                      "follow up with the clinician.", "ACOG_PLT")
        return _f(key, value, 0, "Normal", "150 x10^9/L or above.", "ACOG_PLT")

    if key == "upcr":
        if value >= 0.3:
            return _f(key, value, 2, "Proteinuria", "0.3 or above meets the proteinuria criterion used for "
                      "pre-eclampsia.", "ACOG_PE")
        return _f(key, value, 0, "Below 0.3", "Below the proteinuria criterion (0.3).", "ACOG_PE")

    if key == "urine_24h":
        if value >= 300:
            return _f(key, value, 2, "Proteinuria", "300 mg/24 h or more meets the proteinuria criterion used for "
                      "pre-eclampsia.", "ACOG_PE")
        return _f(key, value, 0, "Below 300 mg", "Below 300 mg/24 h.", "ACOG_PE")

    if key == "dipstick":
        if value >= 2:
            return _f(key, value, 2, "Proteinuria", "2+ or more meets the dipstick criterion, which is used only "
                      "when quantitative tests are not available. Confirm with a protein/creatinine ratio.", "ACOG_PE")
        if value > 0:
            return _f(key, value, 1, "Trace / 1+", "Below the 2+ criterion. Confirm with a protein/creatinine ratio "
                      "if blood pressure is raised.", "ACOG_PE")
        return _f(key, value, 0, "Negative", "No protein detected.", "ACOG_PE")

    if key == "hcg":
        if value < HCG_NEGATIVE_BELOW:
            lvl = 1 if pregnancy == "Pregnant" else 0
            msg = ("Negative range (<5 mIU/mL)." + (" This does not match the recorded pregnancy status."
                                                    if pregnancy == "Pregnant" else ""))
            return _f(key, value, lvl, "Negative", msg, "HCG")
        if value < HCG_POSITIVE_FROM:
            return _f(key, value, 1, "Indeterminate", "5–24 mIU/mL. Repeat after a few days to confirm.", "HCG")
        lvl = 1 if pregnancy == "Not pregnant" else 0
        msg = ("Positive range (>=25 mIU/mL)." + (" This does not match the recorded pregnancy status."
                                                  if pregnancy == "Not pregnant" else ""))
        return _f(key, value, lvl, "Positive", msg, "HCG")

    raise KeyError(key)


def evaluate_all(rows, trimester=None, pregnancy="Pregnant") -> list[LabFlag]:
    """rows: iterable of (key, value, unit). Later rows of the same analyte replace earlier ones."""
    latest = {}
    for key, value, unit in rows:
        if key in ANALYTES:
            latest[key] = to_canonical(key, value, unit)
    return [evaluate(k, latest[k], trimester, pregnancy) for k in ORDER if k in latest]


def preeclampsia_check(sbp: float, dbp: float, ga_weeks: Optional[float], flags: list[LabFlag]) -> Optional[LabFlag]:
    """Combine the vital signs with urine protein and platelets (ACOG criteria). Returns a flag or None."""
    raised = sbp >= 140 or dbp >= 90
    severe = sbp >= 160 or dbp >= 110
    if not raised:
        return None
    by = {f.key: f for f in flags}
    protein = any(by.get(k) and by[k].level >= 2 for k in ("upcr", "urine_24h", "dipstick"))
    low_plt = bool(by.get("platelets") and by["platelets"].value is not None and by["platelets"].value < 100)
    after20 = ga_weeks is not None and ga_weeks >= 20
    bp = f"BP {sbp:.0f}/{dbp:.0f} mmHg"
    mk = lambda lvl, lab, msg: LabFlag("pe", "Blood pressure + labs", None, "", lvl, lab, msg, "ACOG_PE")
    if after20 and (protein or low_plt):
        what = " and ".join(x for x, ok in (("proteinuria", protein), ("platelets <100 x10^9/L", low_plt)) if ok)
        return mk(3, "Features of pre-eclampsia",
                  f"{bp} after 20 weeks with {what}. These are diagnostic features of pre-eclampsia: "
                  "same-day clinical assessment is needed.")
    if severe:
        return mk(3, "Severe-range BP", f"{bp} is in the severe range (>=160/110). Needs prompt clinical review.")
    if protein or low_plt:
        when = "before 20 weeks" if (ga_weeks is not None and ga_weeks < 20) else "with gestational age unknown"
        return mk(2, "Raised BP with abnormal labs", f"{bp} {when}, with abnormal urine protein or platelets. "
                  "Needs clinical review.")
    if after20 and not any(k in by for k in ("upcr", "urine_24h")):
        got = "Only a dipstick result below 2+ was entered" if "dipstick" in by else "No urine protein result was entered"
        return mk(1, "Raised BP – check urine protein", f"{bp} after 20 weeks. {got}; a protein/creatinine ratio "
                  "helps assess pre-eclampsia.")
    return None
