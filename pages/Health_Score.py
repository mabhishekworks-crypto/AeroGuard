import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from rul_v2 import load_rul_v2, build_features, DATA_DIR
from anomaly_engine import build_detector
from health_score import health_score

st.set_page_config(page_title="Engine Health Score", layout="wide")
st.title("Engine Health Score")

COLORS = {"Healthy": "#2e9e5b", "Monitor": "#7fbf3f", "Warning": "#e69f00", "Critical": "#d33f3f"}


@st.cache_resource
def get_all():
    model, features = load_rul_v2()
    raw = pd.read_csv(os.path.join(DATA_DIR, "test_FD001_descriptive.csv"))
    df, _ = build_features(raw)
    anomaly_raw, _, _ = build_detector("FD001")
    # align anomaly status to the feature rows by engine and cycle
    key = anomaly_raw.set_index(["engine", "cycle"])["anomaly_status"]
    df = df.set_index(["engine", "cycle"])
    df["anomaly_status"] = key.reindex(df.index).values
    df = df.reset_index()
    df["pred_rul"] = np.clip(model.predict(df[features]), 0, None)
    return df


df = get_all()

engines = sorted(df["engine"].unique().tolist())
engine_id = st.sidebar.selectbox("Engine ID", engines)
eng = df[df["engine"] == engine_id].sort_values("cycle")
cycle = st.sidebar.slider("Cycle", int(eng["cycle"].min()), int(eng["cycle"].max()),
                          int(eng["cycle"].max()))

row = eng[eng["cycle"] == cycle].iloc[0]
res = health_score(row["pred_rul"], row["anomaly_status"], cycle)

st.markdown(
    f"<div style='padding:20px;border-radius:10px;background:{COLORS[res['health_class']]};"
    f"color:white;text-align:center'><div style='font-size:14px'>Engine health</div>"
    f"<div style='font-size:40px;font-weight:700'>{res['health_class']}</div>"
    f"<div style='font-size:18px'>Health score {res['score']} / 100</div></div>",
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
c1.metric("RUL component (50%)", f"{res['rul_score']:.1f}", f"predicted RUL {row['pred_rul']:.1f}")
c2.metric("Anomaly component (30%)", f"{res['anomaly_score']}", row["anomaly_status"])
c3.metric("Wear component (20%)", f"{res['wear_score']:.1f}", f"cycle {cycle}")

if res["rul_override"]:
    st.warning("The predicted RUL is lower than the score alone suggests, so the class has been raised "
               "to match the RUL.")

# score across all cycles
rows = []
for _, r in eng.iterrows():
    s = health_score(r["pred_rul"], r["anomaly_status"], int(r["cycle"]))
    rows.append({"cycle": int(r["cycle"]), "score": s["score"], "class": s["health_class"]})
trend = pd.DataFrame(rows)

st.subheader(f"Health score across cycles: Engine {engine_id}")
fig = go.Figure()
fig.add_trace(go.Scatter(x=trend["cycle"], y=trend["score"], mode="lines",
                         line=dict(color="#1f77b4", width=2), name="Health score"))
for cut, name in [(75, "Healthy"), (50, "Monitor"), (25, "Warning")]:
    fig.add_hline(y=cut, line_dash="dash", line_color=COLORS[name.replace("Healthy", "Healthy")],
                  annotation_text=f"{name} ≥ {cut}")
fig.add_vline(x=cycle, line_color="gray")
fig.update_layout(height=380, xaxis_title="Cycle", yaxis_title="Health score (0 to 100)",
                  yaxis=dict(range=[0, 105]))
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Score = 50% RUL (Task 3 model) + 30% anomaly status (Task 2) + 20% wear (cycle count). "
    "The class is raised to match the RUL if the RUL alone is more severe. "
    "The RUL model was trained on all 100 engines, so these scores are training-set fit."
)