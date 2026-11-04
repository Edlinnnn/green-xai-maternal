# =====================================================================
# Green XAI web app (UI-5 Risk Prediction, UI-6 Explainability)
# Place in the project root (next to run_all.py). First run once:
#     python scripts/12_sba_report.py
# then:
#     streamlit run app.py
# =====================================================================
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
st.set_page_config(page_title='Green XAI Maternal Health', page_icon='🩺', layout='wide')
MODEL_FILE = Path(__file__).resolve().parent / 'models' / 'sba_xgb_multiclass.joblib'

if not MODEL_FILE.exists():
    st.error(f'Model file not found: {MODEL_FILE}. Run `python scripts/12_sba_report.py` first, then reload this page.')
    st.stop()


@st.cache_resource
def load():
    b = joblib.load(MODEL_FILE)
    train = b['X_train'].copy()
    train['RiskLevel'] = b['y_train']
    return b, train


bundle, train = load()
model, FEATS = bundle['model'], bundle['features']
CLASSES = bundle['classes']
meta = {'test_accuracy': bundle['test_accuracy']}
scaler = None
LABELS = ['LOW RISK', 'MID RISK', 'HIGH RISK']
COLOURS = ['#1e8449', '#b9770e', '#c0392b']
UNITS = {'Age': ('years', 10, 70, 25.0), 'SystolicBP': ('mmHg', 60, 200, 120.0),
         'DiastolicBP': ('mmHg', 40, 130, 80.0), 'BS': ('mmol/L', 3.0, 25.0, 7.5),
         'BodyTemp': ('°F', 95.0, 106.0, 98.0), 'HeartRate': ('bpm', 40, 180, 76.0)}
NICE = {'BS': 'Blood glucose (BS)', 'SystolicBP': 'Systolic BP', 'DiastolicBP': 'Diastolic BP',
        'BodyTemp': 'Body temperature', 'HeartRate': 'Heart rate', 'Age': 'Age'}


def to_model(df):
    return df


def proba(arr):
    return model.predict_proba(pd.DataFrame(np.asarray(arr, dtype=float), columns=FEATS))


def shap_class(sv, k):
    if isinstance(sv, list):
        return np.asarray(sv[k])
    sv = np.asarray(sv)
    return sv[:, :, k] if sv.ndim == 3 else sv


# ---------------- sidebar ----------------
st.sidebar.markdown('### Green XAI Maternal Health')
st.sidebar.caption('Role: Clinician')
st.sidebar.markdown(f"**Active model:** XGBoost  \n**Test accuracy:** {meta['test_accuracy']*100:.2f}%  \n**Macro-F1:** {bundle['test_macro_f1']:.3f}")
st.sidebar.info('Decision support only. Final clinical judgement rests with a qualified practitioner.')

tab1, tab2 = st.tabs(['🩺 Risk Prediction', '🔍 Explainability'])

# ---------------- UI-5: Risk prediction ----------------
with tab1:
    st.header('Risk Prediction')
    st.caption("Enter the patient's vitals. Allowed ranges are shown under each field.")
    left, right = st.columns([1.15, 1])
    with left:
        vals = {}
        for r in range(0, len(FEATS), 2):
            cols = st.columns(2)
            for f, col in zip(FEATS[r:r + 2], cols):
                unit, lo, hi, default = UNITS.get(f, ('', -1e9, 1e9, float(train[f].median())))
                dec = f in ('BS', 'BodyTemp')
                with col:
                    vals[f] = st.number_input(f'{NICE.get(f, f)} ({unit})', min_value=float(lo), max_value=float(hi),
                                              value=float(default), step=0.1 if dec else 1.0,
                                              format='%.1f' if dec else '%.0f',
                                              help=f'Allowed {lo}–{hi} {unit}')
                    st.caption(f'Allowed {lo}–{hi} {unit}')
        if st.button('Predict risk', type='primary'):
            st.session_state['x'] = pd.DataFrame([vals])[FEATS]
    with right:
        if 'x' in st.session_state:
            x = st.session_state['x']
            p = proba(x.values)[0]; k = int(p.argmax())
            st.session_state['k'] = k
            st.markdown(f"<div style='padding:14px;border-radius:12px;border:3px solid {COLOURS[k]};"
                        f"text-align:center;font-size:30px;font-weight:700;color:{COLOURS[k]}'>● {LABELS[k]}</div>",
                        unsafe_allow_html=True)
            st.markdown('**Class probabilities**')
            for j, name in enumerate(LABELS):
                st.progress(float(p[j]), text=f'{name.title()}: {p[j]*100:.1f}%')
            out = [f for f in FEATS if not (train[f].min() <= x[f].iloc[0] <= train[f].max())]
            if out:
                st.warning('Outside the training-data range: ' + ', '.join(out))
            st.caption('Open the Explainability tab to see why.')
        else:
            st.info('Enter the vitals and press **Predict risk**.')

# ---------------- UI-6: Explainability ----------------
with tab2:
    st.header('Why this prediction?')
    if 'x' not in st.session_state:
        st.info('Make a prediction first.')
    else:
        x, k = st.session_state['x'], st.session_state['k']
        sv = shap_class(shap.TreeExplainer(model).shap_values(to_model(x)), k)[0]
        lime_exp = LimeTabularExplainer(train[FEATS].values, feature_names=FEATS, class_names=CLASSES,
                                        mode='classification', discretize_continuous=True, random_state=42)
        e = lime_exp.explain_instance(x.values[0], proba, labels=[k], num_features=len(FEATS), num_samples=5000)
        lw = np.zeros(len(FEATS))
        for f, w in e.as_map()[k]: lw[f] = w
        top = [FEATS[j] for j in np.argsort(-np.abs(sv))[:3]]
        st.markdown(f"Predicted **{LABELS[k]}**. Risk is mainly driven by **{top[0]}**, **{top[1]}** and **{top[2]}**.")

        a, b = st.columns(2)
        for col, values, title in [(a, sv, 'SHAP contribution'), (b, lw, 'LIME weight')]:
            o = np.argsort(np.abs(values))
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.barh([f'{FEATS[j]} = {round(x.iloc[0, j], 2):g}' for j in o], values[o],
                    color=['#e74c3c' if v > 0 else '#3498db' for v in values[o]], edgecolor='k')
            ax.axvline(0, color='k', lw=0.8); ax.set_title(f'{title} toward {LABELS[k]}', fontweight='bold')
            plt.tight_layout(); col.pyplot(fig); plt.close(fig)

        rho = spearmanr(np.abs(sv), np.abs(lw)).correlation
        t1, t2 = set(np.argsort(-np.abs(sv))[:3]), set(np.argsort(-np.abs(lw))[:3])
        m1, m2, m3 = st.columns(3)
        m1.metric('Spearman ρ (SHAP vs LIME)', f'{rho:.2f}')
        m2.metric('Top-3 Jaccard', f'{len(t1 & t2) / len(t1 | t2):.2f}')
        m3.metric('Agreement', 'High' if rho >= 0.5 else 'Low')

        st.subheader('What could lower the risk? (DiCE counterfactuals, Age fixed)')
        if k == 0:
            st.success('Predicted LOW RISK - no counterfactuals needed.')
        else:
            try:
                import dice_ml
                from sklearn.pipeline import make_pipeline
                clf = make_pipeline(scaler, model) if scaler is not None else model
                d = dice_ml.Data(dataframe=train[FEATS + ['RiskLevel']], continuous_features=FEATS,
                                 outcome_name='RiskLevel')
                exp = dice_ml.Dice(d, dice_ml.Model(model=clf, backend='sklearn'), method='random')
                ranges = {f: [float(UNITS[f][1]), float(UNITS[f][2])] for f in FEATS if f in UNITS and f != 'Age'}
                cf = None
                for target in [0, k - 1]:
                    try:
                        r = exp.generate_counterfactuals(x, total_CFs=3, desired_class=target,
                                                         features_to_vary=[f for f in FEATS if f != 'Age'],
                                                         permitted_range=ranges, random_seed=42)
                        cf = r.cf_examples_list[0].final_cfs_df
                        if cf is not None and len(cf): break
                    except Exception:
                        continue
                if cf is None or not len(cf):
                    st.warning('No valid counterfactual found within clinical ranges.')
                else:
                    cf = cf.copy(); cf[FEATS] = cf[FEATS].astype(float).round(1); cf['Predicted'] = [LABELS[int(v)] for v in cf['RiskLevel']]
                    cur = x.copy(); cur['Predicted'] = LABELS[k]
                    table = pd.concat([cur, cf[FEATS + ['Predicted']]], ignore_index=True)
                    table.index = ['Current'] + [f'Option {i}' for i in range(1, len(table))]
                    def hl(row):
                        if row.name == 'Current': return [''] * len(row)
                        return ['background-color:#fff2b3' if c in FEATS and row[c] != table.loc['Current', c] else ''
                                for c in row.index]
                    st.dataframe(table.style.apply(hl, axis=1).format({f: '{:.1f}' for f in FEATS}))
                    st.caption('For clinical discussion only, not a treatment plan. Highlighted cells are the changed values.')
            except Exception as err:
                st.error(f'Counterfactual generation failed: {err}')