"""Patient context and eligibility gate for the maternal triage model.

The triage models were trained only on records of pregnant women (UCI Maternal
Health Risk dataset). Before a prediction is shown, the app records who the
person is and checks that the maternal model is applicable:

    * sex                        female / male / not recorded
    * pregnancy status           pregnant / not pregnant / unknown
    * gestational age (weeks)    optional; used to derive the trimester for lab checks

The gate never changes a prediction. It only decides whether the maternal model
may be used for this person, and it explains why when it may not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SEX_OPTIONS = ("Female", "Male", "Not recorded")
PREGNANCY_OPTIONS = ("Pregnant", "Not pregnant", "Unknown")

# hCG interpretation used for the consistency check (serum, mIU/mL = IU/L).
# Common laboratory convention: <5 negative, 5-24 indeterminate, >=25 positive.
HCG_NEGATIVE_BELOW = 5.0
HCG_POSITIVE_FROM = 25.0

ELIGIBLE, BLOCKED, CONFIRM = "eligible", "blocked", "confirm"


def trimester(ga_weeks: Optional[float]) -> Optional[int]:
    """Trimester from completed weeks of gestation (ACOG convention).

    First: up to 13 weeks 6 days; second: 14 weeks 0 days to 27 weeks 6 days;
    third: 28 weeks 0 days onwards. Returns None when the age is unknown.
    """
    if ga_weeks is None or ga_weeks <= 0:
        return None
    if ga_weeks < 14:
        return 1
    if ga_weeks < 28:
        return 2
    return 3


def hcg_status(hcg: Optional[float]) -> Optional[str]:
    """'negative' | 'indeterminate' | 'positive' | None."""
    if hcg is None:
        return None
    if hcg < HCG_NEGATIVE_BELOW:
        return "negative"
    if hcg < HCG_POSITIVE_FROM:
        return "indeterminate"
    return "positive"


@dataclass
class PatientContext:
    sex: str = "Female"
    pregnancy: str = "Pregnant"
    ga_weeks: Optional[float] = None

    @property
    def trimester(self) -> Optional[int]:
        return trimester(self.ga_weeks) if self.pregnancy == "Pregnant" else None


@dataclass
class GateResult:
    status: str                       # eligible | blocked | confirm
    title: str
    message: str
    notes: list[str] = field(default_factory=list)

    @property
    def can_score(self) -> bool:
        return self.status == ELIGIBLE


def check(ctx: PatientContext, hcg: Optional[float] = None) -> GateResult:
    """Decide whether the maternal triage model may score this person.

    hcg: optional serum beta-hCG (mIU/mL) from a verified lab report. It is used
    only to point out inconsistencies; it never overrides what the user entered.
    """
    notes: list[str] = []
    hs = hcg_status(hcg)

    if ctx.sex == "Male":
        return GateResult(
            BLOCKED, "Maternal model not applicable",
            "The triage model was trained only on records of pregnant women, so it is not used for this person. "
            "Vital signs should be interpreted with adult (non-pregnancy) reference ranges.")

    if ctx.pregnancy == "Not pregnant":
        if hs == "positive":
            notes.append(f"The verified beta-hCG ({hcg:g} mIU/mL) is in the positive range. "
                         "Please re-check the pregnancy status.")
        return GateResult(
            BLOCKED, "Maternal model not applicable",
            "The person is recorded as not pregnant. The maternal triage model is only valid during pregnancy, "
            "so no maternal risk is shown.", notes)

    if ctx.pregnancy == "Unknown":
        if hs == "positive":
            msg = (f"The verified beta-hCG ({hcg:g} mIU/mL) is in the positive range, which suggests pregnancy. "
                   "Confirm the pregnancy and set the status to Pregnant to use the triage model.")
        elif hs == "indeterminate":
            msg = (f"The verified beta-hCG ({hcg:g} mIU/mL) is indeterminate (5-24 mIU/mL). "
                   "Repeat the test after a few days (laboratories commonly suggest 72-96 hours) before using the triage model.")
        elif hs == "negative":
            msg = (f"The verified beta-hCG ({hcg:g} mIU/mL) is negative. "
                   "The maternal triage model is not used unless pregnancy is confirmed.")
        else:
            msg = ("Pregnancy status is unknown. Confirm pregnancy (for example with a beta-hCG test) "
                   "before using the maternal triage model.")
        return GateResult(CONFIRM, "Pregnancy not confirmed", msg, notes)

    # Pregnant
    if ctx.sex == "Not recorded":
        notes.append("Sex is not recorded; the model is used because the person is recorded as pregnant.")
    if hs == "negative":
        notes.append(f"The verified beta-hCG ({hcg:g} mIU/mL) is negative although the person is recorded as "
                     "pregnant. Check the report and the pregnancy status.")
    if ctx.ga_weeks is None or ctx.ga_weeks <= 0:
        notes.append("Gestational age is not entered, so trimester-specific lab ranges cannot be applied.")
    elif ctx.ga_weeks > 42:
        notes.append("Gestational age above 42 weeks: please check the entry.")
    return GateResult(ELIGIBLE, "Maternal model applicable",
                      "The person is recorded as pregnant, so the maternal triage model is used.", notes)
