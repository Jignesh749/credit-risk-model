"""Streamlit app: score a loan applicant and explain the decision.

Run:  streamlit run app.py   (train first with: python train.py)
"""
from pathlib import Path

import joblib
import pandas as pd
import shap
import streamlit as st

from src.data import load_data, split_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "credit_model.joblib"

st.set_page_config(page_title="Credit Risk Scorer", page_icon="💳")
st.title("Credit Risk Scorer")
st.caption("XGBoost model trained on the German Credit dataset, with SHAP explanations.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, threshold = bundle["model"], bundle["threshold"]
X, _, categorical = split_features(load_data())

st.sidebar.header("Applicant")
row = {}
for col in X.columns:
    if col in categorical:
        options = sorted(X[col].unique())
        row[col] = st.sidebar.selectbox(col.replace("_", " "), options)
    else:
        lo, hi = int(X[col].min()), int(X[col].max())
        row[col] = st.sidebar.number_input(col.replace("_", " "), lo, hi, int(X[col].median()))

applicant = pd.DataFrame([row])
proba = float(model.predict_proba(applicant)[0, 1])
decision = "Decline / manual review" if proba >= threshold else "Approve"

c1, c2 = st.columns(2)
c1.metric("Probability of default", f"{proba:.1%}")
c2.metric("Decision", decision, help=f"Cost-optimal threshold: {threshold:.2f}")

prep, clf = model.named_steps["prep"], model.named_steps["clf"]
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
values = shap.TreeExplainer(clf).shap_values(prep.transform(applicant))[0]
contrib = (
    pd.DataFrame({"feature": names, "impact": values})
    .assign(abs=lambda d: d.impact.abs())
    .sort_values("abs", ascending=False)
    .head(8)
    .set_index("feature")["impact"]
)
st.subheader("Top factors behind this score")
st.bar_chart(contrib)
st.caption("Positive values push toward default, negative values toward approval.")
