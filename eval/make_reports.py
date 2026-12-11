"""Generate a synthetic evaluation set of blood reports (Phase 2 of paper 2).

Every report is SYNTHETIC: fictional patients and a fictional laboratory, marked
"SYNTHETIC TEST REPORT" on the page. No real patient data are used.

Output (inside eval/<set>/, set = dev or test):
  reports/text/R01.pdf ...       text-layer PDFs
  reports/scan/R01.png ...       the same pages rendered as degraded "scans"
  ground_truth.csv               one row per lab value printed on each report

Run from the project root:  python eval/make_reports.py --set dev   (and again with --set test)
"""
from __future__ import annotations

import csv
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

import argparse

SETS = {"dev": 2026, "test": 7}       # dev: used while improving the extractor; test: held out, final results only
N_REPORTS = 40
EV = Path(__file__).resolve().parent

# name variants as they appear on real-world report formats
NAMES = {
    "hb": ["Haemoglobin", "Hemoglobin", "Hb", "HGB", "Haemoglobin (Photometry)"],
    "platelets": ["Platelet Count", "PLT", "Platelets", "Thrombocyte Count"],
    "ferritin": ["Serum Ferritin", "Ferritin"],
    "folate": ["Serum Folate", "Folic Acid", "Folate"],
    "b12": ["Vitamin B12", "Vit B-12", "Cyanocobalamin"],
    "tsh": ["TSH (Ultrasensitive)", "Thyroid Stimulating Hormone", "TSH"],
    "hba1c": ["Glycated Haemoglobin (HbA1c)", "HbA1c", "A1C"],
    "hcg": ["Beta HCG", "Serum Beta hCG", "Total hCG"],
    "upcr": ["Urine Protein/Creatinine Ratio", "UPCR"],
    "dipstick": ["Urine Albumin", "Urine Protein"],
}
# (printed unit, factor to canonical) per analyte; canonical units follow gxai.labs
UNITS = {
    "hb": [("g/dL", 1.0), ("g/L", 0.1), ("gm%", 1.0)],
    "platelets": [("Lakhs/cumm", 100.0), ("x10^3/uL", 1.0), ("/cumm", 0.001)],
    "ferritin": [("ng/mL", 1.0), ("ug/L", 1.0)],
    "folate": [("ng/mL", 1.0), ("nmol/L", 1 / 2.266)],
    "b12": [("pg/mL", 1.0), ("pmol/L", 1.355)],
    "tsh": [("uIU/mL", 1.0), ("mIU/L", 1.0)],
    "hba1c": [("%", 1.0), ("mmol/mol", None)],
    "hcg": [("mIU/mL", 1.0)],
    "upcr": [("mg/mg", 1.0)],
    "dipstick": [("", None)],
}
# canonical ranges to sample from: (low, high) covering normal and abnormal values
RANGES = {
    "hb": (6.5, 13.5), "platelets": (80, 380), "ferritin": (5, 120), "folate": (2.0, 18.0),
    "b12": (150, 700), "tsh": (0.05, 11.0), "hba1c": (4.6, 7.4), "hcg": (2, 90000), "upcr": (0.05, 0.9),
}
DIP_GRADES = ["Nil", "Trace", "1+", "2+", "3+"]
DISTRACTORS = [("MCH", "28.1", "pg"), ("MCHC", "33.0", "g/dL"), ("MPV", "9.8", "fL"),
               ("RDW-CV", "13.9", "%"), ("PDW", "12.4", "fL"), ("Total WBC Count", "8,400", "/cumm")]
REF = {"hb": "11.5 - 15.0", "platelets": "1.5 - 4.5", "ferritin": "13 - 150", "folate": "> 4.0",
       "b12": "211 - 911", "tsh": "0.27 - 4.20", "hba1c": "4.0 - 5.6", "hcg": "-", "upcr": "< 0.20", "dipstick": "Nil"}


def printed_value(key, canon, unit, factor, rng):
    """Return (printed text, canonical value actually represented)."""
    if key == "dipstick":
        g = rng.choice(DIP_GRADES)
        return g, g
    if key == "hba1c" and unit == "mmol/mol":
        mm = round((canon - 2.15) * 10.929)
        return str(mm), round(mm / 10.929 + 2.15, 1)
    v = canon / factor
    if key == "platelets":
        if unit == "/cumm":
            n = int(round(v / 1000.0) * 1000)
            txt = f"{n:,}" if rng.random() < 0.5 else _indian(n)
            return txt, n * factor
        if unit.startswith("Lakh"):
            v = round(v, 2)
            return f"{v:.2f}", v * factor
        v = int(round(v))
        return str(v), v * factor
    if key == "hcg":
        n = int(round(v))
        return (f"{n:,}" if n >= 1000 else str(n)), float(n)
    if key in ("b12", "ferritin") or (key == "hb" and unit == "g/L"):
        n = int(round(v))
        return str(n), n * factor
    d = 2 if key in ("tsh", "upcr") else 1
    v = round(v, d)
    return f"{v:.{d}f}", v * factor


def _indian(n: int) -> str:  # 250000 -> 2,50,000
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def draw(c, layout, rid, rows, rng):
    w, h = A4
    y = h - 50
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Demo Diagnostics Laboratory")
    c.setFont("Helvetica", 8)
    c.drawRightString(w - 50, y, "SYNTHETIC TEST REPORT - NOT A REAL PATIENT")
    y -= 16
    c.setFont("Helvetica", 9)
    c.drawString(50, y, f"Patient: Test Patient {rid}    Age: {rng.randint(18, 42)} Y    Sex: Female    Ref: Synthetic set")
    y -= 24
    if layout == "table":
        c.setFont("Helvetica-Bold", 9)
        for x, t in ((50, "Test"), (260, "Result"), (340, "Unit"), (430, "Reference range")):
            c.drawString(x, y, t)
        y -= 14
        c.setFont("Helvetica", 9)
        for name, val, unit, ref in rows:
            for x, t in ((50, name), (260, val), (340, unit), (430, ref)):
                c.drawString(x, y, t)
            y -= 14
    elif layout == "colon":
        c.setFont("Helvetica", 9.5)
        for name, val, unit, ref in rows:
            c.drawString(50, y, f"{name} : {val} {unit}".rstrip())
            y -= 15
    else:  # "dense": name, value and unit in one string with reference after
        c.setFont("Helvetica", 9)
        for name, val, unit, ref in rows:
            c.drawString(50, y, f"{name}   {val} {unit}   (Ref: {ref})".replace("  ()", ""))
            y -= 14
    c.setFont("Helvetica-Oblique", 7.5)
    c.drawString(50, 40, "Values generated for software evaluation only. Generated with a fixed random seed.")


def degrade(pdf_bytes, rng) -> Image.Image:
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(io.BytesIO(pdf_bytes))[0]
    im = page.render(scale=200 / 72).to_pil().convert("L")          # 200 dpi
    im = im.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=255)
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    arr = np.asarray(im).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(4, 10), arr.shape)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=rng.randint(55, 80))                 # compression artefacts
    return Image.open(io.BytesIO(buf.getvalue())).convert("L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="dev")
    args = ap.parse_args()
    OUT = EV / args.set
    TXT_DIR, SCAN_DIR = OUT / "reports" / "text", OUT / "reports" / "scan"
    rng = random.Random(SETS[args.set])
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    gt = []
    layouts = ["table", "colon", "dense"]
    for i in range(1, N_REPORTS + 1):
        rid = f"R{i:02d}"
        layout = layouts[(i - 1) % 3]
        keys = rng.sample(list(NAMES), rng.randint(5, 9))
        rows = []
        for key in keys:
            name = rng.choice(NAMES[key])
            unit, factor = rng.choice(UNITS[key])
            canon = rng.uniform(*RANGES[key]) if key in RANGES else None
            txt, canon_val = printed_value(key, canon, unit, factor, rng)
            rows.append((name, txt, unit, REF[key]))
            gt.append({"report": rid, "layout": layout, "key": key, "name_printed": name,
                       "value_printed": txt, "unit_printed": unit, "canonical": canon_val})
        for d in rng.sample(DISTRACTORS, rng.randint(1, 3)):          # rows that must NOT be extracted
            rows.insert(rng.randint(0, len(rows)), (d[0], d[1], d[2], "-"))
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        draw(c, layout, rid, rows, rng)
        c.showPage()
        c.save()
        (TXT_DIR / f"{rid}.pdf").write_bytes(buf.getvalue())
        degrade(buf.getvalue(), rng).save(SCAN_DIR / f"{rid}.png")
    with open(OUT / "ground_truth.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(gt[0]))
        wr.writeheader()
        wr.writerows(gt)
    print(f"{args.set}: {N_REPORTS} reports, {len(gt)} lab values -> {OUT}")


if __name__ == "__main__":
    main()
