# FROZEN COPY of gxai/report_extract.py v1.0.0 (Zenodo 10.5281/zenodo.25017230), used only as the evaluation baseline.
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

from gxai.labs import ANALYTES, DIPSTICK

# Test-name patterns, most specific first. A line is assigned to the first analyte that matches.
PATTERNS = [
    ("hba1c", r"\b(hb\s*a1c|hba1c|a1c|glyc(?:at)?ed\s+ha?emoglobin|glycosylated\s+ha?emoglobin)\b"),
    ("hcg", r"(\bbeta[\s-]*h\.?c\.?g\b|β[\s-]*h\.?c\.?g|\bb[\s-]*h\.?c\.?g\b|\bh\.?c\.?g\b|chorionic\s+gonadotrop)"),
    ("upcr", r"(protein\s*[/:]\s*creatinine|protein\s+creatinine\s+ratio|\bupcr\b|\bupc\s*ratio\b)"),
    ("urine_24h", r"(24\s*-?\s*h(?:ou)?rs?\.?\s+urine\s+protein|urine\s+protein\s*,?\s*24\s*-?\s*h|24\s*hr\s+urinary\s+protein)"),
    ("dipstick", r"(urine\s+(?:protein|albumin)|\balbumin\s*\(urine\)|proteinuria|urinary\s+protein)"),
    ("ferritin", r"\bferritin\b"),
    ("folate", r"\b(folate|folic\s+acid)\b"),
    ("b12", r"(vit(?:amin)?\.?\s*b\s*-?\s*12|\bb12\b|cobalamin|cyanocobalamin)"),
    ("tsh", r"(\btsh\b|thyroid\s+stimulating\s+hormone|thyrotropin)"),
    ("platelets", r"(platelet|\bplt\b|thrombocyte)"),
    ("hb", r"(ha?emoglobin|\bhgb\b|\bhb\b(?!\s*a1c))"),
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
                  ("10^3", "x10^3/µL"), ("10*3", "x10^3/µL"), ("thou", "x10^3/µL"), ("k/ul", "x10^3/µL"),
                  ("/cumm", "/cumm"), ("/cu mm", "/cumm"), ("/mm3", "/cumm"), ("/µl", "/µL"), ("/ul", "/µL")],
    "upcr": [("mg/mmol", "mg/mmol"), ("mg/mg", "mg/mg"), ("g/g", "g/g")],
    "urine_24h": [("g/24", "g/24 h"), ("mg/24", "mg/24 h"), ("mg/day", "mg/24 h"), ("g/day", "g/24 h")],
    "hcg": [("miu/ml", "mIU/mL"), ("iu/l", "IU/L")],
}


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


def parse_text(text: str) -> list[Extracted]:
    """Find known tests in report text. Returns one row per test line found (first value after the name)."""
    rows: list[Extracted] = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if len(line) < 3:
            continue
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
            rows.append(Extracted(key, val_txt.replace(",", ""), unit, line, note))
            break
    # keep the first occurrence of each test (reports often repeat names in footnotes)
    seen, out = set(), []
    for r in rows:
        if r.key not in seen:
            seen.add(r.key)
            out.append(r)
    return out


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
            text = "\n".join((p.extract_text() or "") for p in reader.pages[:20])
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
            return "\n".join(pytesseract.image_to_string(im) for im in pages), "ocr"
        except Exception as e:
            return f"OCR failed ({e}). Enter the values by hand.", "none"
    if name.endswith((".png", ".jpg", ".jpeg")):
        if not ocr_available():
            return ("Reading photos needs the Tesseract OCR engine, which is not installed. "
                    "Enter the values in the table by hand, or install Tesseract (see the README)."), "none"
        try:
            import pytesseract
            from PIL import Image
            return pytesseract.image_to_string(Image.open(io.BytesIO(data))), "ocr"
        except Exception as e:
            return f"OCR failed ({e}). Enter the values by hand.", "none"
    return "Unsupported file type. Upload a PDF, TXT, PNG or JPG file.", "none"
