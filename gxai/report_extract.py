"""Read lab values from an uploaded blood report so that the user can verify them.

Supported inputs: text-based PDF, .txt/.csv, and images (PNG/JPG) when the
optional OCR engine (Tesseract + pytesseract) is installed. Scanned PDFs without
a text layer are treated like images.

Extraction is deliberately conservative: it looks for known test names, takes the
first number after the name on the same line, and guesses the unit. Every row is
shown to the user in an editable table and must be confirmed before any check is
run. Nothing extracted here is used without that confirmation.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Optional

from .labs import ANALYTES, DIPSTICK

# Test-name patterns, most specific first. A line is assigned to the first analyte that matches.
PATTERNS = [
    ("hba1c", r"(\bhb\s*a[1il]c\b|\ba[1il]c\b|glyc(?:at)?ed\s+ha?emoglobin|glycosylated\s+ha?emoglobin)"),
    ("hcg", r"(\bbeta[\s-]*h\.?c\.?g\b|β[\s-]*h\.?c\.?g|\bb[\s-]*h\.?c\.?g\b|h\.?c\.?g\b|chorionic\s+gonadotrop)"),
    ("upcr", r"(protein\s*[/:]\s*creatinine|protein\s+creatinine\s+ratio|\bupcr\b|\bupc\s*ratio\b)"),
    ("urine_24h", r"(24\s*-?\s*h(?:ou)?rs?\.?\s+urine\s+protein|urine\s+protein\s*,?\s*24\s*-?\s*h|24\s*hr\s+urinary\s+protein)"),
    ("dipstick", r"(urine\s+(?:protein|albumin)|\balbumin\s*\(urine\)|proteinuria|urinary\s+protein)"),
    ("ferritin", r"\bferritin\b"),
    ("folate", r"\b(folate|folic\s+acid)\b"),
    ("b12", r"(vit(?:amin)?\.?\s*b\s*-?\s*12|\bb12\b|cobalamin|cyanocobalamin)"),
    ("tsh", r"(\btsh\b|thyroid\s+stimulating\s+hormone|thyrotropin)"),
    ("platelets", r"(platelet|\bplt\b|thrombocyte)"),
    ("hb", r"(ha?emoglobin|\bhgb\b|\bhb\b(?!\s*a[1il]c))"),
    # urine routine reports often list protein/albumin with a grade only, e.g. "Albumin : Nil"
    ("dipstick", r"^\s*(albumin|protein)\b(?=.*\b(nil|trace|negative|absent)\b|.*\+)"),
]
# lines that mention a test name but report a different measurement
EXCLUDE = {
    "hb": re.compile(r"corpuscular|\bmchc?\b|\brdw\b|electrophoresis|\bhplc\b", re.I),
    "platelets": re.compile(r"mean\s+platelet|\bmpv\b|\bpdw\b|plateletcrit|\bpct\b|distribution\s+width|"
                            r"large\s+cell|\bp-?lcr\b|aggregation", re.I),
    "tsh": re.compile(r"receptor|\btrab\b", re.I),
    "hcg": re.compile(r"free\s+beta.*(pappa|double|dual)|double\s+marker", re.I),
}
_COMPILED = [(k, re.compile(p, re.I)) for k, p in PATTERNS]

NUM = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"          # 2,50,000 / 250,000 / 10.5
_NUM_RE = re.compile(NUM)
_DIP_RE = re.compile(r"(\+{1,4}|[1-4]\s*\+|trace|nil|negative|absent|\bneg\b)", re.I)

# unit spellings seen on reports -> unit keys used in labs.ANALYTES
UNIT_ALIASES = {
    "hb": [("g/dl", "g/dL"), ("gm/dl", "g/dL"), ("gm%", "g/dL"), ("g%", "g/dL"), ("g/l", "g/L"), ("mmol/l", "mmol/L")],
    "ferritin": [("ng/ml", "ng/mL"), ("µg/l", "µg/L"), ("ug/l", "µg/L"), ("mcg/l", "µg/L")],
    "folate": [("ng/ml", "ng/mL"), ("nmol/l", "nmol/L"), ("µg/l", "µg/L"), ("ug/l", "µg/L")],
    "b12": [("pg/ml", "pg/mL"), ("pmol/l", "pmol/L"), ("ng/l", "ng/L")],
    "tsh": [("µiu/ml", "µIU/mL"), ("uiu/ml", "µIU/mL"), ("miu/l", "mIU/L"), ("mu/l", "mU/L"), ("µu/ml", "µIU/mL")],
    "hba1c": [("mmol/mol", "mmol/mol"), ("%", "%")],
    "platelets": [("lakh", "lakh/cumm"), ("lac", "lakh/cumm"), ("10^9", "x10^9/L"), ("10*9", "x10^9/L"),
                  ("10^3", "x10^3/µL"), ("10*3", "x10^3/µL"), ("x1043", "x10^3/µL"), ("x10a3", "x10^3/µL"),
                  ("x103/", "x10^3/µL"), ("10³", "x10^3/µL"), ("thou", "x10^3/µL"), ("k/ul", "x10^3/µL"),
                  ("/cumm", "/cumm"), ("/cu mm", "/cumm"), ("/mm3", "/cumm"), ("/µl", "/µL"), ("/ul", "/µL")],
    "upcr": [("mg/mmol", "mg/mmol"), ("mg/mg", "mg/mg"), ("g/g", "g/g")],
    "urine_24h": [("g/24", "g/24 h"), ("mg/24", "mg/24 h"), ("mg/day", "mg/24 h"), ("g/day", "g/24 h")],
    "hcg": [("miu/ml", "mIU/mL"), ("iu/l", "IU/L")],
}


# frequent OCR confusions in units (lower-case, spaces removed before matching)
OCR_FIXES = [("uiu/ml", "µiu/ml"), ("ulu/ml", "µiu/ml"), ("mlu/ml", "miu/ml"), ("miv/l", "miu/l"),
             ("mmol/mo!", "mmol/mol"), ("mmol/mo1", "mmol/mol"), ("pmolil", "pmol/l"), ("ng/mi", "ng/ml"),
             ("pg/mi", "pg/ml"), ("g/di", "g/dl")]

# physiologically plausible ranges in canonical units; values outside are flagged for the user to check
# (typical causes: a lost decimal point in OCR, or the wrong unit)
PLAUSIBLE = {"hb": (3, 20), "platelets": (5, 1500), "ferritin": (0.5, 3000), "folate": (0.3, 50),
             "b12": (30, 5000), "tsh": (0.001, 150), "hba1c": (3, 20), "hcg": (0, 1_000_000),
             "upcr": (0, 30), "urine_24h": (0, 20000)}


@dataclass
class Extracted:
    key: str
    value: Optional[str]           # as text, so dipstick grades and numbers share one column
    unit: str
    line: str
    note: str = ""


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def guess_unit(key: str, value: Optional[float], text_after: str) -> tuple[str, str]:
    """Return (unit, note). Uses the text after the number first, then the size of the value."""
    low = text_after.lower().replace(" ", "")
    for bad, good in OCR_FIXES:
        low = low.replace(bad, good)
    for alias, unit in UNIT_ALIASES.get(key, []):
        if alias.replace(" ", "") in low[:25]:
            return unit, ""
    a = ANALYTES[key]
    if value is None:
        return a.unit, ""
    # fall back to typical magnitudes; flag the guess so the user checks it
    if key == "hb":
        return ("g/L", "unit guessed from value") if value > 30 else ("g/dL", "unit guessed from value")
    if key == "platelets":
        if value < 10:
            return "lakh/cumm", "unit guessed from value"
        if value > 5000:
            return "/cumm", "unit guessed from value"
        return "x10^9/L", "unit guessed from value"
    if key == "hba1c":
        return ("mmol/mol", "unit guessed from value") if value > 20 else ("%", "unit guessed from value")
    if key == "urine_24h":
        return ("g/24 h", "unit guessed from value") if value < 20 else ("mg/24 h", "unit guessed from value")
    if key in ("b12", "folate"):
        return a.unit, "unit not found on the report – please check"
    return a.unit, "unit not found on the report – please check"


def _matches_any(line: str) -> bool:
    return any(rx.search(line) for _, rx in _COMPILED)


def plausibility_note(key: str, value: Optional[str], unit: str) -> str:
    """Return a note when the converted value is outside a physiologically plausible range."""
    if key not in PLAUSIBLE or value is None:
        return ""
    from .labs import to_canonical
    v = to_canonical(key, value, unit)
    lo, hi = PLAUSIBLE[key]
    if v is not None and not (lo <= v <= hi):
        return "value outside the plausible range – check the number and unit (possible reading error)"
    return ""


def parse_text(text: str) -> list[Extracted]:
    """Find known tests in report text. Returns one row per test line found (first value after the name).

    If a test name stands alone on its line (as in some table layouts), the next lines are searched for
    its value, stopping at the next line that names another test.
    """
    rows: list[Extracted] = []
    lines = [" ".join(r.split()) for r in text.splitlines()]
    for i, line in enumerate(lines):
        if len(line) < 3:
            continue
        if not _NUM_RE.search(line) and not _DIP_RE.search(line) and _matches_any(line):
            extra = []
            for nxt in lines[i + 1:i + 4]:
                if not nxt:
                    continue
                if _matches_any(nxt):
                    break
                extra.append(nxt)
                if _NUM_RE.search(nxt) or _DIP_RE.search(nxt):
                    # take the unit too if it sits on the following line
                    j = i + 1 + lines[i + 1:i + 4].index(nxt)
                    if j + 1 < len(lines) and lines[j + 1] and not _matches_any(lines[j + 1]):
                        extra.append(lines[j + 1])
                    break
            line = " ".join([line] + extra)
        for key, rx in _COMPILED:
            m = rx.search(line)
            if not m:
                continue
            if key in EXCLUDE and EXCLUDE[key].search(line):
                continue
            rest = line[m.end():]
            # skip a leading method/specimen bracket, e.g. "Haemoglobin (Photometry) 10.2 g/dL"
            rest_clean = re.sub(r"^\s*[\(\[][^\)\]]{0,40}[\)\]]", " ", rest)
            if key == "dipstick":
                d = _DIP_RE.search(rest_clean)
                if d:
                    tok = d.group(1).lower().replace(" ", "")
                    if tok in DIPSTICK or tok.rstrip("+").isdigit():
                        rows.append(Extracted(key, tok, "grade", line))
                        break
                n = _NUM_RE.search(rest_clean)
                if n:  # a number after "urine protein" is usually mg/dL or mg/24 h, not a dipstick grade
                    rows.append(Extracted("urine_24h" if "24" in line else key, n.group(1),
                                          "mg/24 h" if "24" in line else "grade", line,
                                          "number found for urine protein – check which test this is"))
                break
            n = _NUM_RE.search(rest_clean)
            if not n:
                break
            # skip numbers that are clearly part of the test name, e.g. "B12" handled by the pattern, or "24 h"
            val_txt = n.group(1)
            try:
                v = _to_float(val_txt)
            except ValueError:
                break
            unit, note = guess_unit(key, v, rest_clean[n.end():])
            if key == "platelets" and "," in val_txt and unit not in ("/cumm", "/µL"):
                unit, note = "/cumm", "unit guessed from value"
            value = val_txt.replace(",", "")
            note = "; ".join(x for x in (note, plausibility_note(key, value, unit)) if x)
            rows.append(Extracted(key, value, unit, line, note))
            break
    # keep the first occurrence of each test (reports often repeat names in footnotes)
    seen, out = set(), []
    for r in rows:
        if r.key not in seen:
            seen.add(r.key)
            out.append(r)
    return out


def _page_text(page) -> str:
    """Text of one PDF page, keeping each table row on one line where the PDF allows it."""
    try:
        t = page.extract_text(extraction_mode="layout")
        if t and t.strip():
            return t
    except Exception:
        pass
    return page.extract_text() or ""


OCR_CONFIG = "--psm 6"   # treat the page as one block of text: keeps table rows on one line


def ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_text(data: bytes, filename: str) -> tuple[str, str]:
    """Return (text, how). how: 'pdf-text' | 'text' | 'ocr' | 'none' (with a reason in text if none)."""
    name = filename.lower()
    if name.endswith((".txt", ".csv")):
        return data.decode("utf-8", errors="ignore"), "text"
    if name.endswith(".pdf"):
        text = ""
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(_page_text(p) for p in reader.pages[:20])
        except Exception as e:  # damaged or encrypted PDF
            return f"Could not read the PDF ({e}).", "none"
        if len(text.strip()) > 20:
            return text, "pdf-text"
        if not ocr_available():
            return ("This PDF has no text layer (it is probably a scan) and OCR is not installed. "
                    "Enter the values in the table by hand, or install Tesseract (see the README)."), "none"
        try:
            import pypdfium2 as pdfium
            import pytesseract
            pdf = pdfium.PdfDocument(io.BytesIO(data))
            pages = [pdf[i].render(scale=2.5).to_pil() for i in range(min(len(pdf), 5))]
            return "\n".join(pytesseract.image_to_string(im, config=OCR_CONFIG) for im in pages), "ocr"
        except Exception as e:
            return f"OCR failed ({e}). Enter the values by hand.", "none"
    if name.endswith((".png", ".jpg", ".jpeg")):
        if not ocr_available():
            return ("Reading photos needs the Tesseract OCR engine, which is not installed. "
                    "Enter the values in the table by hand, or install Tesseract (see the README)."), "none"
        try:
            import pytesseract
            from PIL import Image
            return pytesseract.image_to_string(Image.open(io.BytesIO(data)), config=OCR_CONFIG), "ocr"
        except Exception as e:
            return f"OCR failed ({e}). Enter the values by hand.", "none"
    return "Unsupported file type. Upload a PDF, TXT, PNG or JPG file.", "none"
