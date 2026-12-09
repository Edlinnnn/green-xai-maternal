# =====================================================================
# Green XAI · Maternal High-Risk Triage — interactive prototype
#
# Uses the leakage-free pipelines from the journal pipeline (run_all.py):
#   models/binary_<m>.joblib       High risk vs not, with the 95%-sensitivity triage threshold
#   models/multiclass_<m>.joblib   Low / Mid / High
#   results/*.csv                  nested-CV and Green AI results shown in the app
# Run:   streamlit run app.py
# Needs: pip install plotly   (all other packages are already in requirements.txt)
# Pregnancy & labs tab: pypdf reads text-based PDF reports; Tesseract OCR is optional (photos, scans).
# Synthetic test:  PowerShell  $env:GXAI_CONFIG="config_demo.yaml"; streamlit run app.py
# =====================================================================
import html
import io
import json
import os
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gxai.config import ROOT, load_config
from gxai.data import load_processed, xy
from gxai.explain import lime_weights, shap_values
from gxai.context import PREGNANCY_OPTIONS, SEX_OPTIONS, PatientContext
from gxai.context import check as context_check
from gxai.labs import ANALYTES, NAME_TO_KEY, ORDER, SOURCES, evaluate_all, preeclampsia_check
from gxai.models import MODEL_NAMES, TREE_MODELS
from gxai.report_extract import extract_text, ocr_available, parse_text

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Maternal High-Risk Triage", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- constants
CFG_FILE = ROOT / os.environ.get("GXAI_CONFIG", "config.yaml")
TEAL, RED, AMBER, GREEN, INK, MUTED = "#0F766E", "#C0392B", "#B7791F", "#2F855A", "#1F2937", "#6B7280"
AXIS = "rgba(128,128,128,0.9)"   # visible on light and dark backgrounds
TICK = "#F59E0B"
LEVEL_COL = {0: GREEN, 1: AMBER, 2: RED}
LABELS3 = ["Low", "Mid", "High"]
FIELDS = {  # unit, min, max, step, default, plain name
    "Age": ("years", 10.0, 70.0, 1.0, 25.0, "Age"),
    "SystolicBP": ("mmHg", 60.0, 200.0, 1.0, 120.0, "Systolic BP"),
    "DiastolicBP": ("mmHg", 40.0, 130.0, 1.0, 80.0, "Diastolic BP"),
    "BS": ("mmol/L", 3.0, 25.0, 0.1, 7.5, "Blood glucose"),
    "BodyTemp": ("°F", 95.0, 106.0, 0.1, 98.0, "Body temperature"),
    "HeartRate": ("bpm", 40.0, 180.0, 1.0, 76.0, "Heart rate"),
}
PRESETS = {
    "Typical low-risk": {"Age": 25, "SystolicBP": 110, "DiastolicBP": 70, "BS": 6.9, "BodyTemp": 98.0, "HeartRate": 76},
    "Hypertensive": {"Age": 32, "SystolicBP": 150, "DiastolicBP": 100, "BS": 7.5, "BodyTemp": 98.0, "HeartRate": 80},
    "High glucose": {"Age": 30, "SystolicBP": 115, "DiastolicBP": 75, "BS": 12.0, "BodyTemp": 98.0, "HeartRate": 80},
    "BP + glucose": {"Age": 45, "SystolicBP": 145, "DiastolicBP": 95, "BS": 15.0, "BodyTemp": 98.0, "HeartRate": 78},
    "Young, with fever": {"Age": 17, "SystolicBP": 90, "DiastolicBP": 60, "BS": 7.5, "BodyTemp": 102.0, "HeartRate": 88},
}
LAB_COLS = ["Test", "Value", "Unit", "From report", "Note"]
ALL_UNITS = sorted({u for a in ANALYTES.values() for u in a.units})
SAMPLE_REPORT = """SAMPLE DIAGNOSTICS LAB      (synthetic example report)
Haemoglobin (Photometry)          10.2   g/dL      12.0 - 15.0
Mean Corpuscular Haemoglobin      27.1   pg        27 - 32
Platelet Count                    1.32   Lakhs/cumm 1.5 - 4.5
Serum Ferritin                    11.4   ng/mL     13 - 150
Folic Acid                        6.2    ng/mL     > 5.4
Vitamin B12                       245    pg/mL     211 - 911
TSH (Ultrasensitive)              2.10   uIU/mL    0.27 - 4.20
Glycated Haemoglobin (HbA1c)      5.6    %
Beta HCG                          48,210 mIU/mL
URINE ROUTINE
Albumin : Trace
"""
PHENO_TEXT = {
    "Glycemic-driven": ("🍬", "The flag comes mainly from blood glucose. Consider glucose follow-up (e.g. screening for gestational diabetes)."),
    "Hypertensive-driven": ("🫀", "The flag comes mainly from blood pressure. Consider BP follow-up (e.g. assessment for hypertensive disorders)."),
    "Mixed": ("⚖️", "Blood pressure and glucose both push the risk up, so both need attention."),
    "Other-driven": ("🌡️", "Neither blood pressure nor glucose dominates; other signs (e.g. temperature, age) drive the flag."),
}

# ---------------------------------------------------------------- styling
st.markdown(f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1320px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.hero {{background:{TEAL}; color:#fff; border-radius:16px; padding:18px 24px; margin-bottom:14px;
        display:flex; justify-content:space-between; align-items:center; gap:18px; flex-wrap:wrap;}}
.hero h1 {{color:#fff; font-size:1.55rem; margin:0; padding:0;}}
.hero p {{margin:2px 0 0 0; opacity:.9; font-size:.92rem;}}
.hero .stats {{display:flex; gap:10px; flex-wrap:wrap;}}
.hero .stat {{background:rgba(255,255,255,.14); border-radius:10px; padding:6px 12px; text-align:center; min-width:92px;}}
.hero .stat b {{display:block; font-size:1.05rem;}}
.hero .stat span {{font-size:.72rem; opacity:.85;}}
.verdict {{border-radius:14px; padding:16px 18px; color:#fff; margin-bottom:6px;}}
.verdict .big {{font-size:1.7rem; font-weight:800; line-height:1.15;}}
.verdict .sub {{font-size:.92rem; opacity:.95; margin-top:4px;}}
.chip {{display:inline-block; padding:1px 9px; border-radius:999px; font-size:.74rem; font-weight:700; color:#fff;}}
.reason {{display:flex; gap:10px; align-items:flex-start; padding:7px 0; border-bottom:1px solid rgba(128,128,128,0.2);}}
.reason:last-child {{border-bottom:none;}}
.reason .arrow {{font-weight:800; font-size:1.05rem; width:18px; text-align:center;}}
.muted {{color:{MUTED}; font-size:.86rem;}}
.optcard .muted, .pheno .muted {{color:#4B5563;}}
.optcard {{border:1px solid #E5E7EB; border-radius:12px; padding:12px 14px; background:#fff; color:{INK}; height:100%;}}
.optcard .risk {{font-size:1.35rem; font-weight:800; color:{GREEN};}}
.pheno {{border-radius:14px; padding:14px 16px; background:#F0FDFA; border:1px solid #99F6E4; color:{INK};}}
.pheno .name {{font-size:1.25rem; font-weight:800; color:{TEAL};}}
div[data-testid="stMetricValue"] {{font-size:1.45rem;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading (cached)
@st.cache_resource(show_spinner="Loading models…")
def load_base():
    cfg = load_config(CFG_FILE)
    mdir, rdir = cfg.models_path, cfg.results
    sel_file = rdir / "selected_model.json"
    selected = json.loads(sel_file.read_text())["model"] if sel_file.exists() else "xgb"
    available = sorted(p.stem.split("_", 1)[1] for p in mdir.glob("binary_*.joblib"))
    if not available:
        return cfg, None, [], None, None
    df = load_processed(cfg, "dedup")
    X, y2 = xy(cfg, df, "binary")
    split = rdir / "holdout_split.csv"
    if split.exists():
        s = pd.read_csv(split)
        tr = s.idx[s.set == "train"].values
        X, y2 = X.iloc[tr].reset_index(drop=True), y2.iloc[tr].reset_index(drop=True)
    return cfg, selected, available, X, y2


@st.cache_resource(show_spinner=False)
def load_bundle(task, name):
    p = load_base()[0].models_path / f"{task}_{name}.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def read_result(name):
    p = load_base()[0].results / name
    if not p.exists():
        return None
    return pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text())


def model_summary():
    """Per-model nested-CV means + Green AI numbers (whatever is available)."""
    cv = read_result("cv_dedup_binary.csv")
    gr = read_result("green_dedup_binary.csv")
    rows = []
    for m in AVAILABLE:
        b = load_bundle("binary", m)
        r = {"key": m, "Model": MODEL_NAMES.get(m, m), "Threshold": float(b["threshold"])}
        if cv is not None and m in set(cv.model):
            d = cv[cv.model == m]
            for k, lab in (("auc", "AUC"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity")):
                if k in d:
                    r[lab] = d[k].mean()
        if gr is not None and m in set(gr.model):
            g = gr[gr.model == m].iloc[0]
            r["Train CO₂e (mg)"] = g.get("co2_train_mg", np.nan)
            r["Lifecycle CO₂e (g/yr)"] = g.get("co2_lifecycle_g", np.nan)
            r["Pareto"] = bool(g.get("pareto_lifecycle", False))
            r["Rank-sum"] = g.get("rank_sum", np.nan)
            r["AP"] = g.get("perf", np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


cfg, SELECTED, AVAILABLE, XTR, Y2 = load_base()
if not AVAILABLE:
    st.error(f"No trained models found in `{cfg.models_path}`. Run `python run_all.py` (at least steps 01, 02 and 05) first.")
    st.stop()


# ---------------------------------------------------------------- helpers
def fmt(f, v):
    unit, *_ = FIELDS[f]
    return f"{v:.1f} {unit}" if f in ("BS", "BodyTemp") else f"{v:.0f} {unit}"


def ref_status(f, v):
    """Clinical reference flag for display only (not used by the model). Returns (label, level 0-2)."""
    if f == "SystolicBP":
        return ("Severe" if v >= 160 else "High" if v >= 140 else "Elevated" if v >= 120 else "Normal",
                2 if v >= 140 else 1 if v >= 120 else 0)
    if f == "DiastolicBP":
        return ("Severe" if v >= 110 else "High" if v >= 90 else "Elevated" if v >= 80 else "Normal",
                2 if v >= 90 else 1 if v >= 80 else 0)
    if f == "BS":
        return ("High" if v >= 11.1 else "Raised" if v >= 7.8 else "Normal", 2 if v >= 11.1 else 1 if v >= 7.8 else 0)
    if f == "BodyTemp":
        return ("Fever" if v >= 100.4 else "Slightly raised" if v >= 99.5 else "Normal", 2 if v >= 100.4 else 1 if v >= 99.5 else 0)
    if f == "HeartRate":
        return ("Fast" if v > 110 else "Upper normal" if v > 100 else "Slow" if v < 50 else "Normal",
                2 if v > 110 else 1 if (v > 100 or v < 50) else 0)
    if f == "Age":
        return ("Under 20" if v < 20 else "35 or older" if v >= 35 else "20–34", 1 if (v < 20 or v >= 35) else 0)
    return ("", 0)


def chip(label, level):
    return f"<span class='chip' style='background:{LEVEL_COL[level]}'>{html.escape(label)}</span>"


def patient_df(vals, feats):
    return pd.DataFrame([[float(vals[f]) for f in feats]], columns=feats)


@st.cache_data(show_spinner=False)
def predict(model, vals_t):
    vals = dict(vals_t)
    b2, b3 = load_bundle("binary", model), load_bundle("multiclass", model)
    x = patient_df(vals, b2["features"])
    p = float(b2["pipe"].predict_proba(x)[0, 1])
    p3 = b3["pipe"].predict_proba(x)[0].tolist() if b3 is not None else None
    return p, float(b2["threshold"]), p3


@st.cache_data(show_spinner=False)
def explain_shap(model, vals_t):
    b2 = load_bundle("binary", model)
    x = patient_df(dict(vals_t), b2["features"])
    sv, _ = shap_values(b2["pipe"], model, XTR, x, class_idx=1)
    return np.asarray(sv)[0]


@st.cache_data(show_spinner=False)
def explain_lime(model, vals_t):
    b2 = load_bundle("binary", model)
    x = patient_df(dict(vals_t), b2["features"])
    return lime_weights(b2["pipe"], XTR, x, class_idx=1, seed=cfg["seed"], num_samples=1500)[0]


def phenotype(sv, feats):
    ph = cfg["phenotypes"]
    pos = np.clip(sv, 0, None)
    g = sum(pos[feats.index(f)] for f in ph["glycemic_features"] if f in feats)
    h = sum(pos[feats.index(f)] for f in ph["hypertensive_features"] if f in feats)
    tot = pos.sum()
    if tot <= 0 or (g + h) / tot < ph["min_vital_share"]:
        name = "Other-driven"
    elif g / (g + h) >= ph["dominance_threshold"]:
        name = "Glycemic-driven"
    elif h / (g + h) >= ph["dominance_threshold"]:
        name = "Hypertensive-driven"
    else:
        name = "Mixed"
    return name, (g / (g + h) if g + h > 0 else 0.0), (h / (g + h) if g + h > 0 else 0.0)


def reasons(sv, vals, feats, k=3):
    tot = np.abs(sv).sum() or 1.0
    out = []
    for j in np.argsort(-np.abs(sv))[:k]:
        share = abs(sv[j]) / tot
        strength = "strongly" if share >= 0.35 else "moderately" if share >= 0.15 else "slightly"
        up = sv[j] > 0
        f = feats[j]
        out.append((up, f"<b>{FIELDS[f][5]} {fmt(f, vals[f])}</b> {strength} {'raises' if up else 'lowers'} the risk"
                        f" <span class='muted'>({share:.0%} of the explanation)</span>"))
    return out


@st.cache_data(show_spinner=False)
def counterfactuals(model, vals_t):
    import dice_ml
    b2 = load_bundle("binary", model)
    pipe, thr, feats = b2["pipe"], float(b2["threshold"]), b2["features"]
    x = patient_df(dict(vals_t), feats)
    d = XTR.copy(); d["y"] = Y2.values
    vary = [f for f in feats if f != "Age"]
    ranges = {f: [float(max(lo, XTR[f].min())), float(min(hi, XTR[f].max()))]
              for f, (lo, hi) in cfg["uci"]["plausible_ranges"].items() if f in vary}
    exp = dice_ml.Dice(dice_ml.Data(dataframe=d, continuous_features=feats, outcome_name="y"),
                       dice_ml.Model(model=pipe, backend="sklearn"), method="random")
    r = exp.generate_counterfactuals(x, total_CFs=3, desired_class=0, features_to_vary=vary, permitted_range=ranges,
                                     random_seed=cfg["seed"], stopping_threshold=float(np.clip(1 - thr + 1e-3, 0.5, 0.999)),
                                     verbose=False)
    cf = r.cf_examples_list[0].final_cfs_df
    if cf is None or not len(cf):
        return []
    cf = cf[feats].astype(float)
    pc = pipe.predict_proba(cf)[:, 1]
    keep = pc < thr
    return [(row.to_dict(), float(p)) for (_, row), p, k in zip(cf.iterrows(), pc, keep) if k]


@st.cache_data(show_spinner=False)
def ice(model, vals_t, f, n=60):
    b2 = load_bundle("binary", model)
    feats = b2["features"]
    _, lo, hi, *_ = FIELDS[f]
    grid = np.linspace(lo, hi, n)
    X = pd.DataFrame([dict(vals_t)] * n)[feats].astype(float)
    X[f] = grid
    return grid, b2["pipe"].predict_proba(X)[:, 1]


def gauge(p, thr, flag):
    col = RED if flag else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 40, "color": col}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%", "tickfont": {"size": 11}},
               "bar": {"color": col, "thickness": 0.32},
               "steps": [{"range": [0, thr * 100], "color": "#E6F4EA"}, {"range": [thr * 100, 100], "color": "#FDECEA"}],
               "threshold": {"line": {"color": TICK, "width": 4}, "thickness": 0.9, "value": thr * 100}},
        title={"text": "High-risk probability<br><span style='font-size:0.75em;color:#6B7280'>amber line = triage threshold</span>",
               "font": {"size": 14}}))
    fig.update_layout(height=250, margin=dict(l=25, r=25, t=60, b=5), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def bar_explain(values, vals, feats, title):
    o = np.argsort(np.abs(values))
    fig = go.Figure(go.Bar(
        x=values[o], y=[f"{FIELDS[feats[j]][5]} = {fmt(feats[j], vals[feats[j]])}" for j in o], orientation="h",
        marker_color=[RED if v > 0 else TEAL for v in values[o]],
        hovertemplate="%{y}<br>contribution %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=AXIS, line_width=1)
    fig.update_layout(title=dict(text=title, font=dict(size=14)), height=300, margin=dict(l=10, r=10, t=40, b=30),
                      xaxis_title="◀ lowers risk      raises risk ▶", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.22)", zeroline=False)
    return fig


def report_html(vals, model, p, thr, flag, p3, rs, ph, cfs, ctx=None, lab_flags=None):
    rows = "".join(f"<tr><td>{FIELDS[f][5]}</td><td>{fmt(f, v)}</td><td>{ref_status(f, v)[0]}</td></tr>" for f, v in vals.items())
    rr = "".join(f"<li>{'▲' if up else '▼'} {t}</li>" for up, t in rs)
    cf = "".join("<li>" + ", ".join(f"{FIELDS[f][5]} {fmt(f, vals[f])} → {fmt(f, v)}" for f, v in c.items()
                                    if abs(v - vals[f]) > 1e-6) + f" (risk {q:.0%})</li>" for c, q in cfs) or "<li>Not generated</li>"
    lv = " · ".join(f"{LABELS3[i]} {q:.0%}" for i, q in enumerate(p3)) if p3 else "n/a"
    col = RED if flag else GREEN
    cx = (f"<p><b>Patient context:</b> {ctx.sex} · {ctx.pregnancy}"
          + (f" · {ctx.ga_weeks:.0f} weeks (trimester {ctx.trimester})" if ctx.trimester else "") + "</p>") if ctx else ""
    lab = ("<h3>Verified lab values (pregnancy thresholds; not model inputs)</h3><table><tr><th>Test</th><th>Value</th>"
           "<th>Result</th><th>Explanation</th></tr>"
           + "".join(f"<tr><td>{f.name}</td><td>{f.shown_value} {f.unit}</td><td>{f.label}</td><td>{f.message}</td></tr>"
                     for f in lab_flags) + "</table>") if lab_flags else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Triage summary</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:760px;margin:28px auto;color:#1F2937}}
h1{{font-size:22px;margin:0}} .v{{background:{col};color:#fff;border-radius:10px;padding:12px 16px;font-size:20px;font-weight:700;margin:14px 0}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #E5E7EB;padding:6px 8px;text-align:left}} th{{background:#F3F4F6}}
.m{{color:#6B7280;font-size:13px}}</style></head><body>
<h1>Maternal high-risk triage summary</h1><div class="m">{datetime.now():%d %b %Y, %H:%M} · model: {MODEL_NAMES.get(model, model)} · decision support only</div>
<div class="v">{'HIGH RISK: refer' if flag else 'Not high risk'} — probability {p:.0%} (threshold {thr:.0%})</div>
{cx}<p><b>Risk level (3-class model):</b> {lv}</p>
<h3>Vital signs</h3><table><tr><th>Measure</th><th>Value</th><th>Reference flag</th></tr>{rows}</table>
<h3>Main reasons</h3><ul>{rr}</ul>
<p><b>Risk pattern:</b> {ph}</p>
<h3>Changes that would bring the risk below the threshold</h3><ul>{cf}</ul>{lab}
<p class="m">Generated by the Green XAI prototype (Karunya Institute of Technology and Sciences). Not a diagnosis; final clinical judgement rests with a qualified practitioner.</p>
</body></html>"""


# ---------------------------------------------------------------- session defaults
for f, (_, lo, hi, step, dflt, _) in FIELDS.items():
    st.session_state.setdefault(f"v_{f}", dflt)


st.session_state.setdefault("ctx_sex", "Female")
st.session_state.setdefault("ctx_preg", "Pregnant")
st.session_state.setdefault("ctx_ga", 0.0)


def apply_preset():
    name = st.session_state.get("preset")
    if name in PRESETS:
        for f, v in PRESETS[name].items():
            st.session_state[f"v_{f}"] = float(v)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🩺 Green XAI")
    st.caption("Maternal high-risk triage · trained on de-duplicated UCI data")
    st.markdown("**Patient context**")
    st.radio("Sex", SEX_OPTIONS, key="ctx_sex", horizontal=True)
    st.radio("Pregnancy status", PREGNANCY_OPTIONS, key="ctx_preg", horizontal=True)
    st.number_input("Gestational age (weeks; 0 = not known)", min_value=0.0, max_value=45.0, step=1.0, format="%.0f",
                    key="ctx_ga", disabled=st.session_state["ctx_preg"] != "Pregnant")
    CTX = PatientContext(st.session_state["ctx_sex"], st.session_state["ctx_preg"],
                         st.session_state["ctx_ga"] or None)
    GATE = context_check(CTX, st.session_state.get("lab_hcg"))
    if CTX.trimester:
        st.caption(f"Trimester {CTX.trimester}")
    if not GATE.can_score:
        st.warning(GATE.title, icon="⛔" if GATE.status == "blocked" else "⚠️")
    st.divider()
    default = AVAILABLE.index(SELECTED) if SELECTED in AVAILABLE else 0
    MODEL = st.selectbox("Model", AVAILABLE, index=default,
                         format_func=lambda m: MODEL_NAMES.get(m, m) + ("  ★ selected" if m == SELECTED else ""))
    if MODEL != SELECTED:
        st.caption(f"The recommended model is {MODEL_NAMES.get(SELECTED, SELECTED)}. Thresholds differ between models; "
                   "see the Models & Green AI tab.")
    st.radio("Load an example patient", list(PRESETS), key="preset", index=None, on_change=apply_preset)
    st.divider()
    summ = model_summary().set_index("key")
    r = summ.loc[MODEL]
    if "AUC" in r and pd.notna(r.get("AUC")):
        c1, c2 = st.columns(2)
        c1.metric("CV AUC", f"{r['AUC']:.3f}")
        c2.metric("Sensitivity", f"{r['Sensitivity']:.2f}")
        c1.metric("Specificity", f"{r['Specificity']:.2f}")
        c2.metric("Threshold", f"{r['Threshold']:.0%}")
    st.info("Decision support only. Final clinical judgement rests with a qualified practitioner.", icon="ℹ️")

# ---------------------------------------------------------------- hero
sel = summ.loc[SELECTED] if SELECTED in summ.index else summ.iloc[0]
audit = read_result("audit_report.json")
stats = []
if pd.notna(sel.get("AUC", np.nan)):
    stats.append((f"{sel['AUC']:.3f}", "nested-CV AUC"))
if pd.notna(sel.get("Train CO₂e (mg)", np.nan)):
    stats.append((f"{sel['Train CO₂e (mg)']:.1f} mg", "CO₂e per training"))
if audit:
    stats.append((f"{audit['n_dedup']}", "unique records"))
stats.append((f"{len(AVAILABLE)}", "models compared"))
st.markdown("<div class='hero'><div><h1>Maternal High-Risk Triage</h1><p>Explainable, carbon-aware screening from six routine vital signs</p></div>"
            "<div class='stats'>" + "".join(f"<div class='stat'><b>{a}</b><span>{b}</span></div>" for a, b in stats) + "</div></div>",
            unsafe_allow_html=True)

tabs = st.tabs(["🩺 Triage", "🧪 Pregnancy & labs", "🔍 Why this result?", "🎛️ What-if", "🌱 Models & Green AI", "📋 Batch screening", "ℹ️ About"])

# ================================================================ TAB 1: triage
with tabs[0]:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Patient vital signs")
            st.caption("Values outside the model's training range are flagged. Reference labels are for orientation only.")
            feats = load_bundle("binary", MODEL)["features"]
            for rr in range(0, len(feats), 2):
                cols = st.columns(2)
                for f, col in zip(feats[rr:rr + 2], cols):
                    unit, lo, hi, step, _, name = FIELDS[f]
                    with col:
                        v = st.number_input(f"{name} ({unit})", min_value=lo, max_value=hi, step=step,
                                            format="%.1f" if step < 1 else "%.0f", key=f"v_{f}")
                        lab, lvl = ref_status(f, v)
                        st.markdown(chip(lab, lvl), unsafe_allow_html=True)
    vals = {f: float(st.session_state[f"v_{f}"]) for f in FIELDS}
    vt = tuple(sorted(vals.items()))
    p, thr, p3 = predict(MODEL, vt)
    flag = p >= thr
    sv = explain_shap(MODEL, vt)
    rs = reasons(sv, vals, feats)
    ph_name, g_share, h_share = phenotype(sv, feats)

    with right:
        if not GATE.can_score:
            gcol = MUTED if GATE.status == "blocked" else AMBER
            st.markdown(f"<div class='verdict' style='background:{gcol}'><div class='big'>{'⛔' if GATE.status == 'blocked' else '❔'} "
                        f"{html.escape(GATE.title)}</div><div class='sub'>{html.escape(GATE.message)}</div></div>", unsafe_allow_html=True)
            for n_ in GATE.notes:
                st.caption(n_)
            st.caption("Change the patient context in the sidebar. Reference labels under the inputs use general "
                       "clinical cut-offs and are shown for orientation only.")
        else:
            col = RED if flag else GREEN
            verdict = "HIGH RISK — refer" if flag else "Not high risk"
            sub = ("Probability is above the triage threshold. Refer for clinical assessment." if flag else
                   "Probability is below the triage threshold. Continue routine antenatal care.")
            st.markdown(f"<div class='verdict' style='background:{col}'><div class='big'>{'⚠️' if flag else '✅'} {verdict}</div>"
                        f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
            st.plotly_chart(gauge(p, thr, flag), config={"displayModeBar": False})
            if p3:
                k = int(np.argmax(p3))
                st.markdown(f"**Risk level (3-class model):** {chip(LABELS3[k] + ' risk', k)} "
                            + " · ".join(f"{LABELS3[i]} {q:.0%}" for i, q in enumerate(p3)), unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Main reasons**")
                st.markdown("".join(f"<div class='reason'><span class='arrow' style='color:{RED if up else TEAL}'>{'▲' if up else '▼'}</span>"
                                    f"<span>{t}</span></div>" for up, t in rs), unsafe_allow_html=True)
                if flag:
                    icon, _ = PHENO_TEXT[ph_name]
                    st.markdown(f"<span class='muted'>Risk pattern:</span> **{icon} {ph_name}** — see *Why this result?*", unsafe_allow_html=True)
            out = [FIELDS[f][5] for f in feats if not (XTR[f].min() <= vals[f] <= XTR[f].max())]
            if out:
                st.warning("Outside the range seen in training: " + ", ".join(out) + ". Interpret with extra care.", icon="⚠️")
            if flag and p < 0.5:
                st.caption("Flagged although the probability is below 50%: the threshold is set low on purpose so that "
                           "95% of high-risk women are caught. Missing one costs more than an extra referral.")
            cfs_cached = st.session_state.get(f"cf|{MODEL}|{vt}", [])
            st.download_button("⬇️ Download summary (HTML)", report_html(vals, MODEL, p, thr, flag, p3, rs,
                               ph_name if flag else "not flagged", cfs_cached, CTX, st.session_state.get("lab_flags")),
                               file_name=f"triage_summary_{datetime.now():%Y%m%d_%H%M}.html", mime="text/html")
            for n_ in GATE.notes:
                st.caption("ℹ️ " + n_)
            lf = st.session_state.get("lab_flags") or []
            if lf:
                n_out = sum(f.level >= 2 for f in lf)
                st.caption(f"🧪 Verified lab report: {len(lf)} tests checked, {n_out} outside the pregnancy range "
                           "(see the Pregnancy & labs tab).")

# ================================================================ TAB: pregnancy & labs
with tabs[1]:
    st.markdown("#### Pregnancy context and blood report")
    st.caption("Lab values are checked against published pregnancy thresholds. They are not inputs to the triage model "
               "and do not make a diagnosis.")
    tri_txt = f"trimester {CTX.trimester}" if CTX.trimester else "trimester unknown"
    ga_txt = f"{CTX.ga_weeks:.0f} weeks" if CTX.ga_weeks else "not entered"
    gcol = {"eligible": GREEN, "confirm": AMBER, "blocked": MUTED}[GATE.status]
    st.markdown(f"{chip(CTX.sex, 0 if CTX.sex == 'Female' else 1)} {chip(CTX.pregnancy, 0 if CTX.pregnancy == 'Pregnant' else 1)} "
                f"<span class='muted'>Gestational age: {ga_txt} · {tri_txt} · </span>"
                f"<span class='chip' style='background:{gcol}'>{html.escape(GATE.title)}</span>", unsafe_allow_html=True)
    st.caption("Change the patient context in the sidebar.")

    up_col, info_col = st.columns([1.1, 1], gap="large")
    with up_col:
        st.markdown("**1. Upload the blood report**")
        rep = st.file_uploader("PDF, text file or photo of the report", type=["pdf", "txt", "png", "jpg", "jpeg"],
                               key="lab_file")
        cA, cB = st.columns(2)
        use_sample = cA.button("Try a sample report", key="lab_sample")
        if cB.button("Start an empty table", key="lab_empty"):
            st.session_state["lab_base"] = pd.DataFrame(columns=LAB_COLS)
            st.session_state.pop("lab_src", None)
            st.session_state["lab_ver"] = st.session_state.get("lab_ver", 0) + 1
        src = None
        if rep is not None and st.session_state.get("lab_src") != (rep.name, rep.size):
            src = (rep.name, rep.size, extract_text(rep.getvalue(), rep.name))
        elif use_sample:
            src = ("sample", 0, (SAMPLE_REPORT, "text"))
        if src is not None:
            name, size, (text, how) = src
            st.session_state["lab_src"] = (name, size)
            st.session_state["lab_text"] = (text, how)
            rows = parse_text(text) if how != "none" else []
            st.session_state["lab_base"] = pd.DataFrame(
                [{"Test": ANALYTES[r.key].name, "Value": r.value, "Unit": r.unit, "From report": r.line, "Note": r.note}
                 for r in rows], columns=LAB_COLS)
            st.session_state["lab_ver"] = st.session_state.get("lab_ver", 0) + 1
            st.session_state["labs_ok"] = False
        text, how = st.session_state.get("lab_text", ("", ""))
        if how == "none":
            st.warning(text, icon="⚠️")
        elif text:
            with st.expander("Text read from the report"):
                st.text(text[:6000])
    with info_col:
        st.markdown("**Tests checked**")
        st.markdown("<span class='muted'>" + " · ".join(ANALYTES[k].name for k in ORDER) + "</span>",
                    unsafe_allow_html=True)
        if not ocr_available():
            st.caption("Photos and scanned PDFs need the Tesseract OCR engine (optional). Text-based PDFs work without it.")

    st.markdown("**2. Check every value against the report**")
    st.caption("Correct any value or unit that was read wrongly, delete rows that are not relevant and add missing tests "
               "with the + row button. Values are only used after you confirm them below.")
    base = st.session_state.get("lab_base", pd.DataFrame(columns=LAB_COLS))
    edited = st.data_editor(
        base, num_rows="dynamic", hide_index=True, width="stretch",
        key=f"lab_editor_{st.session_state.get('lab_ver', 0)}",
        column_config={
            "Test": st.column_config.SelectboxColumn("Test", options=[ANALYTES[k].name for k in ORDER], required=True),
            "Value": st.column_config.TextColumn("Value", help="Number, or a dipstick grade such as Trace, 1+, 2+"),
            "Unit": st.column_config.SelectboxColumn("Unit", options=ALL_UNITS),
            "From report": st.column_config.TextColumn("From report", disabled=True, width="large"),
            "Note": st.column_config.TextColumn("Note", disabled=True),
        })
    rows, problems = [], []
    for _, r in edited.dropna(subset=["Test"]).iterrows():
        key = NAME_TO_KEY.get(r["Test"])
        unit = r.get("Unit") if isinstance(r.get("Unit"), str) else ANALYTES[key].unit
        if unit not in ANALYTES[key].units:
            problems.append(f"{r['Test']}: unit '{unit}' does not fit this test (use {', '.join(ANALYTES[key].units)}).")
            continue
        rows.append((key, r.get("Value"), unit))
    for msg in problems:
        st.error(msg, icon="⛔")
    ok = st.checkbox("I have checked every value and unit against the original report", key="labs_ok",
                     disabled=not rows or bool(problems))

    flags = evaluate_all(rows, CTX.trimester, CTX.pregnancy) if (ok and rows and not problems) else []
    st.session_state["lab_flags"] = flags
    new_hcg = next((f.value for f in flags if f.key == "hcg"), None)
    if new_hcg != st.session_state.get("lab_hcg"):
        st.session_state["lab_hcg"] = new_hcg
        st.rerun()

    st.markdown("**3. Results**")
    if not flags:
        st.info("Results appear here after you confirm the values.", icon="ℹ️")
    else:
        vit = {f: float(st.session_state[f"v_{f}"]) for f in ("SystolicBP", "DiastolicBP")}
        pe = preeclampsia_check(vit["SystolicBP"], vit["DiastolicBP"], CTX.ga_weeks, flags) if CTX.pregnancy == "Pregnant" else None
        shown = ([pe] if pe else []) + sorted(flags, key=lambda f: -f.level)
        n_abn = sum(f.level >= 2 for f in shown)
        a, b_, c_ = st.columns(3)
        a.metric("Tests checked", len(flags))
        b_.metric("Outside range", n_abn)
        c_.metric("Need prompt review", sum(f.level == 3 for f in shown))
        if CTX.pregnancy == "Pregnant" and not CTX.trimester:
            st.caption("Gestational age is not entered, so the haemoglobin threshold for trimesters 1 and 3 (11.0 g/dL) is used.")
        for f in shown:
            lvl = min(f.level, 2)
            lab = ("Urgent · " if f.level == 3 else "") + f.label
            val = f"{f.shown_value} {f.unit}".strip() if f.key != "pe" else f"BP {vit['SystolicBP']:.0f}/{vit['DiastolicBP']:.0f} mmHg"
            st.markdown(f"<div class='reason'><span style='min-width:190px'><b>{html.escape(f.name)}</b><br>"
                        f"<span class='muted'>{html.escape(val)}</span></span>"
                        f"<span style='min-width:170px'>{chip(lab, lvl)}</span><span>{html.escape(f.message)}</span></div>",
                        unsafe_allow_html=True)
        used = sorted({f.source for f in shown if f.source})
        with st.expander("Sources of the thresholds"):
            for s in used:
                st.markdown(f"- {SOURCES[s]}")
        out = pd.DataFrame([{"Test": f.name, "Value": f.shown_value, "Unit": f.unit, "Result": f.label,
                             "Level": f.level, "Explanation": f.message, "Source": SOURCES.get(f.source, "")} for f in shown])
        st.download_button("⬇️ Download lab check (CSV)", out.to_csv(index=False), file_name="lab_check.csv", mime="text/csv")
        st.caption("Thresholds come from international guidelines; the laboratory's own reference range and the clinician's "
                   "judgement take precedence.")

# ================================================================ TAB 2: why
with tabs[2]:
    if not GATE.can_score:
        st.info("The explanation is shown only when the maternal triage model applies "
                "(pregnant patient). " + GATE.message, icon="ℹ️")
    else:
        st.markdown(f"#### Why {'is this woman flagged' if flag else 'is this woman not flagged'}?")
        st.markdown("".join(f"<div class='reason'><span class='arrow' style='color:{RED if up else TEAL}'>{'▲' if up else '▼'}</span>"
                            f"<span>{t}</span></div>" for up, t in rs), unsafe_allow_html=True)
        c1, c2 = st.columns([1.35, 1], gap="large")
        with c1:
            st.plotly_chart(bar_explain(sv, vals, feats, "SHAP: how each vital sign moves the risk"), config={"displayModeBar": False})
            st.caption("Red bars push the risk up, teal bars push it down. Longer bars matter more. "
                       f"Units: {'log-odds' if MODEL in TREE_MODELS and MODEL not in ('rf', 'dt') else 'probability'}.")
        with c2:
            if flag:
                icon, text = PHENO_TEXT[ph_name]
                st.markdown(f"<div class='pheno'><div class='muted'>Risk pattern (Task B)</div><div class='name'>{icon} {ph_name}</div>"
                            f"<div style='margin-top:6px'>{text}</div></div>", unsafe_allow_html=True)
                fig = go.Figure(go.Pie(labels=["Blood pressure", "Blood glucose"], values=[h_share, g_share], hole=0.62,
                                       marker_colors=[RED, AMBER], textinfo="percent", textposition="inside", sort=False,
                                       insidetextfont=dict(color="white", size=14)))
                fig.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                                  legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05))
                st.plotly_chart(fig, config={"displayModeBar": False})
                st.caption("Share of the risk-raising explanation coming from blood pressure vs glucose. An explanation of the model, not a diagnosis.")
            else:
                st.success("Not flagged, so no risk pattern is assigned.", icon="✅")

        with st.expander("Cross-check with a second explanation method (LIME)"):
            st.caption("LIME explains the same prediction a different way. If both methods name the same top features, the explanation is more trustworthy.")
            if st.button("Run LIME cross-check", key="lime_btn"):
                with st.spinner("Running LIME…"):
                    lw = explain_lime(MODEL, vt)
                st.session_state[f"lime|{MODEL}|{vt}"] = lw
            lw = st.session_state.get(f"lime|{MODEL}|{vt}")
            if lw is not None:
                from scipy.stats import spearmanr
                rho = spearmanr(np.abs(sv), np.abs(lw)).correlation
                t1, t2 = set(np.argsort(-np.abs(sv))[:3]), set(np.argsort(-np.abs(lw))[:3])
                jac = len(t1 & t2) / len(t1 | t2)
                a, b_, c_ = st.columns(3)
                a.metric("Rank agreement (Spearman ρ)", f"{rho:.2f}")
                b_.metric("Same top-3 features", f"{len(t1 & t2)} of 3")
                c_.metric("Verdict", "Agree" if jac >= 0.5 else "Partly agree" if jac > 0 else "Disagree")
                st.plotly_chart(bar_explain(lw, vals, feats, "LIME weights"), config={"displayModeBar": False})

        st.markdown("#### What would bring the risk below the threshold?")
        if not flag:
            st.success("Already below the triage threshold.", icon="✅")
        else:
            st.caption("DiCE searches for the smallest realistic changes (age kept fixed, values kept within clinical ranges). "
                       "For discussion only, not a treatment plan.")
            if st.button("🔎 Find options", key="cf_btn"):
                with st.spinner("Searching for counterfactuals…"):
                    try:
                        st.session_state[f"cf|{MODEL}|{vt}"] = counterfactuals(MODEL, vt)
                    except Exception as err:
                        st.error(f"Counterfactual search failed: {err}")
            cfs = st.session_state.get(f"cf|{MODEL}|{vt}")
            if cfs is not None:
                if not cfs:
                    st.warning("No realistic option found within clinical ranges.")
                else:
                    cols = st.columns(len(cfs))
                    for i, ((c, q), col) in enumerate(zip(cfs, cols)):
                        changes = [(f, vals[f], c[f]) for f in feats if abs(c[f] - vals[f]) > 0.05]
                        lines = "".join(f"<div>{FIELDS[f][5]}: <b>{fmt(f, a)}</b> → <b>{fmt(f, b)}</b> "
                                        f"<span class='muted'>({b - a:+.1f})</span></div>" for f, a, b in changes)
                        col.markdown(f"<div class='optcard'><div class='muted'>Option {i + 1}</div>{lines}"
                                     f"<div style='margin-top:8px' class='muted'>New risk</div><div class='risk'>{q:.0%}</div>"
                                     f"<div class='muted'>was {p:.0%}</div></div>", unsafe_allow_html=True)

# ================================================================ TAB 3: what-if
with tabs[3]:
    if not GATE.can_score:
        st.info("The what-if explorer is shown only when the maternal triage model applies "
                "(pregnant patient). " + GATE.message, icon="ℹ️")
    else:
        st.markdown("#### What-if explorer")
        st.caption("Each curve shows how this woman's high-risk probability changes if one vital sign changes and everything else stays the same. "
                   "The dot is her current value; the dashed line is the triage threshold.")
        keyf = [f for f in ["SystolicBP", "BS", "DiastolicBP", "BodyTemp", "HeartRate", "Age"] if f in feats]
        pick = st.multiselect("Vital signs to explore", keyf, default=keyf[:4], format_func=lambda f: FIELDS[f][5])
        cols = st.columns(2)
        for i, f in enumerate(pick):
            grid, probs = ice(MODEL, vt, f)
            fig = go.Figure()
            fig.add_hrect(y0=thr, y1=1, fillcolor="rgba(192,57,43,0.06)", line_width=0, layer="below")
            fig.add_trace(go.Scatter(x=grid, y=probs, mode="lines", line=dict(color=TEAL, width=3),
                                     hovertemplate=f"{FIELDS[f][5]} %{{x:.1f}} {FIELDS[f][0]}<br>risk %{{y:.0%}}<extra></extra>"))
            fig.add_hline(y=thr, line_dash="dash", line_color=AXIS, annotation_text="threshold", annotation_position="top left")
            fig.add_trace(go.Scatter(x=[vals[f]], y=[p], mode="markers", marker=dict(size=13, color=RED if flag else GREEN,
                                     line=dict(color="white", width=2)), hovertemplate="current<extra></extra>"))
            fig.update_layout(title=dict(text=f"{FIELDS[f][5]} ({FIELDS[f][0]})", font=dict(size=14)), height=270, showlegend=False,
                              margin=dict(l=10, r=10, t=40, b=30), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="rgba(128,128,128,0.22)"), xaxis=dict(gridcolor="rgba(128,128,128,0.22)"))
            cols[i % 2].plotly_chart(fig, config={"displayModeBar": False})

# ================================================================ TAB 4: models & green AI
with tabs[4]:
    st.markdown("#### Do the other models agree?")
    rows = []
    for m in AVAILABLE:
        pm, tm, _ = predict(m, vt)
        rows.append({"key": m, "Model": MODEL_NAMES.get(m, m) + (" ★" if m == SELECTED else ""), "Risk": pm, "Threshold": tm,
                     "Flag": "High risk" if pm >= tm else "Not high risk"})
    agree = pd.DataFrame(rows)
    n_flag = int((agree.Flag == "High risk").sum())
    st.markdown(f"**{n_flag} of {len(agree)} models** flag this woman as high risk.")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=agree.Risk, y=agree.Model, orientation="h", name="probability",
                         marker_color=[RED if f == "High risk" else GREEN for f in agree.Flag],
                         hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=agree.Threshold, y=agree.Model, mode="markers", name="threshold",
                             marker=dict(symbol="line-ns", size=24, line=dict(width=4, color=TICK)),
                             hovertemplate="threshold %{x:.0%}<extra></extra>"))
    fig.update_layout(height=60 + 34 * len(agree), margin=dict(l=10, r=10, t=10, b=30), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="rgba(128,128,128,0.22)"),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, config={"displayModeBar": False})
    st.caption("Bars: this woman's high-risk probability. Amber ticks: each model's triage threshold (tuned for 95% sensitivity). "
               "Models with very low thresholds produce poorly separated probabilities and flag almost everyone.")

    st.markdown("#### Performance vs carbon (all models)")
    tbl = summ.reset_index(drop=True).copy()
    if "Lifecycle CO₂e (g/yr)" in tbl and "AP" in tbl:
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            fig = go.Figure()
            for _, rr_ in tbl.iterrows():
                is_sel = rr_["Model"] == MODEL_NAMES.get(SELECTED, SELECTED)
                fig.add_trace(go.Scatter(x=[rr_["Lifecycle CO₂e (g/yr)"]], y=[rr_["AP"]], mode="markers+text", text=[rr_["Model"]],
                                         textposition="top center", showlegend=False,
                                         marker=dict(size=16 if is_sel else 11, color=GREEN if rr_.get("Pareto") else "#9CA3AF",
                                                     line=dict(color=TICK if is_sel else "rgba(0,0,0,0)", width=3)),
                                         hovertemplate=f"{rr_['Model']}<br>AP %{{y:.3f}}<br>%{{x:.2f}} g CO₂e/yr<extra></extra>"))
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=40), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              xaxis=dict(type="log", title="Lifecycle CO₂e per year (g, log scale)", gridcolor="rgba(128,128,128,0.22)"),
                              yaxis=dict(title="Average precision", gridcolor="rgba(128,128,128,0.22)"))
            xs = tbl["Lifecycle CO₂e (g/yr)"].astype(float).clip(lower=1e-9); ys = tbl["AP"].astype(float)
            pad = 0.35 * (np.log10(xs.max()) - np.log10(xs.min()) + 0.3)
            fig.update_xaxes(range=[np.log10(xs.min()) - pad, np.log10(xs.max()) + pad])
            fig.update_yaxes(range=[ys.min() - 0.02, ys.max() + 0.03])
            fig.update_traces(cliponaxis=False)
            st.plotly_chart(fig, config={"displayModeBar": False})
            st.caption("Green = on the Pareto front (no other model is both better and greener). Amber outline = selected model.")
        with c2:
            show = tbl[[c for c in ["Model", "AUC", "Specificity", "Threshold", "Train CO₂e (mg)",
                                    "Lifecycle CO₂e (g/yr)", "Rank-sum"] if c in tbl]].sort_values("Rank-sum" if "Rank-sum" in tbl else "Model")
            show = show.rename(columns={"Train CO₂e (mg)": "mg/fit", "Lifecycle CO₂e (g/yr)": "g/yr", "Specificity": "Spec.", "Threshold": "Thr."})
            st.dataframe(show, hide_index=True, column_config={
                "AUC": st.column_config.NumberColumn(format="%.3f"), "Spec.": st.column_config.NumberColumn(format="%.2f"),
                "Thr.": st.column_config.NumberColumn(format="%.2f"), "mg/fit": st.column_config.NumberColumn(format="%.1f"),
                "g/yr": st.column_config.NumberColumn(format="%.2f"), "Rank-sum": st.column_config.NumberColumn(format="%.0f")})
            st.caption("mg/fit = CO₂e per training run; g/yr = lifecycle CO₂e (tuning + training + 1,000,000 screenings). Rank-sum: lower is better. CO₂e at 820 g/kWh (India grid, conference setting). Lifecycle = tuning + training + 1,000,000 screenings per year.")
    else:
        st.info("Run step 04 (python scripts/04_green.py) to show the Green AI comparison.")

# ================================================================ TAB 5: batch
with tabs[5]:
    st.markdown("#### Screen many women at once")
    st.caption(f"Upload a CSV with the columns {', '.join(feats)} (one row per woman). The selected model scores every row. "
               "Add an optional column **Pregnant** (yes/no) to skip anyone not recorded as pregnant.")
    tmpl = pd.DataFrame([PRESETS[k] for k in PRESETS])[feats]
    st.download_button("⬇️ Download a template CSV", tmpl.to_csv(index=False), file_name="triage_template.csv", mime="text/csv")
    up = st.file_uploader("Upload CSV", type=["csv"])
    data = None
    if up is not None:
        data = pd.read_csv(up)
    elif st.button("Try with the example patients"):
        data = tmpl.copy()
    if data is not None:
        low = {c.lower().strip(): c for c in data.columns}
        missing = [f for f in feats if f.lower() not in low]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            X = data[[low[f.lower()] for f in feats]].astype(float)
            X.columns = feats
            X = X.head(5000)
            b2 = load_bundle("binary", MODEL)
            pr = b2["pipe"].predict_proba(X)[:, 1]
            res = X.copy()
            res["High-risk probability"] = pr * 100
            res["Triage"] = np.where(pr >= b2["threshold"], "HIGH RISK: refer", "Not high risk")
            preg_col = low.get("pregnant") or low.get("pregnancy")
            if preg_col:  # optional column: only women recorded as pregnant are scored
                is_preg = (data[preg_col].astype(str).str.strip().str.lower()
                           .isin(["yes", "y", "1", "true", "pregnant"]).head(len(X)).values)
                pr = np.where(is_preg, pr, np.nan)
                res["High-risk probability"] = pr * 100
                res.loc[~is_preg, "Triage"] = "Not scored: not recorded as pregnant"
            if MODEL in TREE_MODELS:
                with st.spinner("Explaining each flagged woman…"):
                    svb, _ = shap_values(b2["pipe"], MODEL, XTR, X, class_idx=1)
                    res["Risk pattern"] = [phenotype(np.asarray(svb)[i], feats)[0] if pr[i] >= b2["threshold"] else "–" for i in range(len(X))]
            a, b_, c_ = st.columns(3)
            a.metric("Women screened", len(res))
            b_.metric("Flagged for referral", int(np.nansum(pr >= b2["threshold"])))
            scored = pr[~np.isnan(pr)]
            c_.metric("Referral rate", f"{(scored >= b2['threshold']).mean():.0%}" if len(scored) else "–")
            st.dataframe(res.sort_values("High-risk probability", ascending=False), hide_index=True,
                         column_config={"High-risk probability": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
            st.download_button("⬇️ Download results CSV", res.to_csv(index=False), file_name="triage_results.csv", mime="text/csv")

# ================================================================ TAB 6: about
with tabs[6]:
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        st.markdown("#### About this prototype")
        st.markdown(
            "This app is the prototype of the project **Green Explainable AI for Maternal High-Risk Triage with Carbon-Aware Model Selection** "
            "(23AI2014, Karunya Institute of Technology and Sciences).\n\n"
            "- **Pregnancy-aware:** the patient context (sex, pregnancy status, gestational age) is checked first, and "
            "the maternal model is only used for women recorded as pregnant.\n"
            "- **Blood report:** an uploaded report is read, every value is confirmed by the user, and pregnancy-relevant "
            "tests are compared with trimester-specific thresholds from WHO, ACOG, ATA and ADA guidance. These checks are "
            "informational and are not model inputs.\n"
            "- **Triage:** flags women who need referral from six routine vital signs, with a threshold tuned for 95% sensitivity.\n"
            "- **Leakage-free:** models are trained and evaluated with 5×5 repeated nested cross-validation on de-duplicated data.\n"
            "- **Explainable:** SHAP explains every prediction, LIME cross-checks it, and DiCE shows realistic changes that would lower the risk.\n"
            "- **Risk patterns:** each flagged woman is described as glycemic-, hypertensive-, mixed- or other-driven.\n"
            "- **Green AI:** every model's energy use was measured over tuning, training and inference, and the selected model "
            "sits on the performance–carbon Pareto front.")
        st.markdown("#### How to read the results")
        st.markdown("- **Probability** is the model's estimate that the woman belongs to the high-risk group.\n"
                    "- **Threshold** is the cut-off for referral. It is set low on purpose so that few high-risk women are missed.\n"
                    "- **Reference labels** under each input (Normal, High, Fever…) use common clinical cut-offs and are shown for orientation only; the model does not use them.")
    with c2:
        if audit:
            st.markdown("#### The data")
            a, b_ = st.columns(2)
            a.metric("Raw records", f"{audit['n_raw']:,}")
            b_.metric("Exact duplicates removed", f"{audit['exact_duplicate_rows']:,}")
            a.metric("Unique records used", f"{audit['n_dedup']:,}")
            b_.metric("Body temperature unit", "°F" if audit["bodytemp_unit_check"]["unit_inferred"] == "degF" else "°C")
            st.caption("Source: UCI Maternal Health Risk dataset (Ahmed, 2020). Duplicates inflated earlier published results, so they were removed.")
        st.warning("Research prototype. Not validated for clinical use. Decisions rest with a qualified practitioner.", icon="⚠️")