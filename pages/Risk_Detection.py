import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from risk_engine import load_models, load_engine_data, predict_engine_risk, risk_history

st.set_page_config(page_title="Engine Failure Risk", layout="wide")
st.title("Engine Failure Risk Detection")

@st.cache_resource
def get_models():
    return load_models()

@st.cache_data
def get_data(fd):
    return load_engine_data(fd)

clf, reg, cols = get_models()

fd = st.sidebar.selectbox("Dataset", ["FD001", "FD002", "FD003", "FD004"])
if fd != "FD001":
    st.sidebar.warning("The models were trained on FD001 only, so results for other sets are less reliable.")
df = get_data(fd)

engines = sorted(df["engine"].unique().tolist())
engine_id = st.sidebar.selectbox("Engine ID", engines)

eng = df[df["engine"] == engine_id]
max_cycle = int(eng["cycle"].max())
min_cycle = int(eng["cycle"].min())
cycle = st.sidebar.slider("Cycle", min_cycle, max_cycle, max_cycle)

res = predict_engine_risk(df, engine_id, clf, reg, cols, cycle=cycle)

COLORS = {"Normal": "#2e9e5b", "Warning": "#e69f00", "Critical": "#d33f3f"}
color = COLORS[res["risk"]]

c1, c2, c3 = st.columns(3)
c1.markdown(
    f"<div style='padding:18px;border-radius:10px;background:{color};color:white;text-align:center'>"
    f"<div style='font-size:14px'>Risk level</div>"
    f"<div style='font-size:34px;font-weight:700'>{res['risk']}</div></div>",
    unsafe_allow_html=True,
)
c2.metric("Predicted RUL (cycles)", res["predicted_rul"])
c3.metric("Engine / Cycle", f"{res['engine']} / {res['cycle']}")

if res["risk"] == "Critical":
    st.error(res["alert"])
elif res["risk"] == "Warning":
    st.warning(res["alert"])
else:
    st.success(res["alert"])

st.subheader("Class probabilities")
p = res["probabilities"]
pc = st.columns(3)
for col, name in zip(pc, ["Normal", "Warning", "Critical"]):
    col.metric(name, f"{p.get(name, 0) * 100:.1f}%")

hist = risk_history(df, engine_id, clf, reg, cols)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["pred_rul"], mode="lines",
                         name="Predicted RUL", line=dict(color="#1f77b4", width=2)))
fig.add_hline(y=80, line_dash="dash", line_color=COLORS["Warning"], annotation_text="Warning (80)")
fig.add_hline(y=30, line_dash="dash", line_color=COLORS["Critical"], annotation_text="Critical (30)")
fig.add_vline(x=res["cycle"], line_color="gray")
fig.update_layout(title=f"Predicted RUL trend: Engine {engine_id}",
                  xaxis_title="Cycle", yaxis_title="RUL (cycles)", height=380)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Risk level per cycle")
rfig = go.Figure()
for name in ["Normal", "Warning", "Critical"]:
    sub = hist[hist["risk"] == name]
    rfig.add_trace(go.Scatter(x=sub["cycle"], y=[name] * len(sub), mode="markers",
                              name=name, marker=dict(color=COLORS[name], size=7)))
rfig.update_layout(height=220, xaxis_title="Cycle",
                   yaxis=dict(categoryorder="array", categoryarray=["Normal", "Warning", "Critical"]))
st.plotly_chart(rfig, use_container_width=True)

st.caption("Risk rule: Critical if RUL ≤ 30, Warning if RUL ≤ 80, otherwise Normal.")