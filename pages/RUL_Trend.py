import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from rul_v2 import load_rul_v2, build_features, rul_trend, DATA_DIR
from risk_engine import load_models

CAP = 125

st.set_page_config(page_title="RUL Trend", layout="wide")
st.title("Remaining Useful Life (RUL) Trend")


@st.cache_resource
def get_v2():
    model, features = load_rul_v2()
    raw = pd.read_csv(os.path.join(DATA_DIR, "test_FD001_descriptive.csv"))
    df, _ = build_features(raw)
    return model, features, df


@st.cache_resource
def get_t1():
    _, reg, cols = load_models()
    return reg, cols


model, features, df = get_v2()
t1_reg, t1_cols = get_t1()

engines = sorted(df["engine"].unique().tolist())
engine_id = st.sidebar.selectbox("Engine ID", engines)

eng_all = df[df["engine"] == engine_id].sort_values("cycle")
cycle = st.sidebar.slider("Cycle", int(eng_all["cycle"].min()), int(eng_all["cycle"].max()),
                          int(eng_all["cycle"].max()))

# Random Forest v2 (the new model)
trend = rul_trend(df, engine_id, model, features)
# Task 1 regressor, for comparison
t1_pred = t1_reg.predict(eng_all[t1_cols]).clip(min=0)
trend["t1_rul"] = t1_pred
trend["true_capped"] = np.clip(trend["RUL"], 0, CAP)

row = trend[trend["cycle"] == cycle].iloc[0]
pred_v2 = float(row["pred_rul"])
pred_t1 = float(row["t1_rul"])
true_cap = float(row["true_capped"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted RUL (new model)", f"{pred_v2:.1f}")
c2.metric("Predicted RUL (Task 1)", f"{pred_t1:.1f}")
c3.metric("True RUL (capped at 125)", f"{true_cap:.0f}")
c4.metric("Engine / Cycle", f"{engine_id} / {cycle}")

st.caption(
    "The new model was trained on all 100 engines, so these curves show training-set fit, "
    "not performance on unseen engines. Use the 5-fold results for the report."
)

st.subheader(f"Predicted RUL across cycles: Engine {engine_id}")
fig = go.Figure()
fig.add_trace(go.Scatter(x=trend["cycle"], y=trend["true_capped"], mode="lines",
                         name="True RUL (capped at 125)", line=dict(color="black", width=2)))
fig.add_trace(go.Scatter(x=trend["cycle"], y=trend["pred_rul"], mode="lines",
                         name="New model (Random Forest)", line=dict(color="#1f77b4", width=2)))
fig.add_trace(go.Scatter(x=trend["cycle"], y=trend["t1_rul"], mode="lines",
                         name="Task 1 regressor", line=dict(color="#999", width=1, dash="dot")))
fig.add_hline(y=80, line_dash="dash", line_color="#e69f00", annotation_text="Warning (80)")
fig.add_hline(y=30, line_dash="dash", line_color="#d33f3f", annotation_text="Critical (30)")
fig.add_vline(x=cycle, line_color="gray")
fig.update_layout(height=420, xaxis_title="Cycle", yaxis_title="RUL (cycles)",
                  yaxis=dict(range=[0, CAP + 10]), legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Prediction error across cycles")
err = go.Figure()
err.add_trace(go.Scatter(x=trend["cycle"], y=trend["pred_rul"] - trend["true_capped"],
                         mode="lines", name="New model", line=dict(color="#1f77b4")))
err.add_trace(go.Scatter(x=trend["cycle"], y=trend["t1_rul"] - trend["true_capped"],
                         mode="lines", name="Task 1 regressor", line=dict(color="#999", dash="dot")))
err.add_hline(y=0, line_color="black")
err.update_layout(height=300, xaxis_title="Cycle", yaxis_title="Predicted minus true (cycles)")
st.plotly_chart(err, use_container_width=True)

with st.expander("Report numbers (5-fold, held-out engines)"):
    st.markdown(
        "| Model | Mean MAE (capped at 125) | Std |\n"
        "|---|---|---|\n"
        "| Task 1 features + GB (baseline) | 9.36 | 1.60 |\n"
        "| New features + GB | 9.20 | 1.81 |\n"
        "| **New features + RF (dashboard model)** | **8.95** | 2.11 |\n"
        "| New features + average | 8.99 | 2.00 |"
    )

st.caption("RUL is capped at 125 for the true curve, the same as the evaluation metric.")