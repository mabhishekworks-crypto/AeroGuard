import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from stream_monitor import EngineMonitor, load_stream, stream_cycles
from maintenance import MaintenanceAdvisor, LEVELS, LEVEL_NUM, HOLD

st.set_page_config(page_title="Maintenance Advisor", layout="wide")
st.title("Predictive Maintenance Advisor")

COLORS = {"No action": "#2e9e5b", "Monitor closely": "#7fbf3f",
          "Schedule inspection": "#e69f00", "Immediate maintenance": "#d33f3f",
          "Warming up": "#555555"}


@st.cache_resource
def get_monitor():
    return EngineMonitor("FD001")


@st.cache_resource
def get_advisor():
    return MaintenanceAdvisor()


@st.cache_data
def get_stream():
    return load_stream("FD001")


def clear_engine(monitor, advisor, e):
    monitor.buf.pop(e, None)
    monitor.base_rows.pop(e, None)
    monitor.base_stats.pop(e, None)
    monitor.last_class.pop(e, None)
    monitor.alerts = [a for a in monitor.alerts if not a.startswith(f"Engine {e},")]
    advisor.reset(e)


def advance(monitor, advisor, reading):
    out = monitor.process(reading)
    if out["health_class"] is None:
        out["recommendation"] = "Warming up"
        out["reasons"] = ["Waiting for enough readings (30 cycles for the sensor baseline)."]
        out["action"] = "Waiting for enough readings."
        out["pending"] = None
        out["pending_count"] = 0
    else:
        rec = advisor.update(
            out["engine"], pred_rul=out["pred_rul"], health_class=out["health_class"],
            risk=out["risk"], status=out["anomaly_status"],
            abnormal_sensor=out.get("abnormal_sensor"), max_z=out.get("max_z"),
        )
        out.update(rec)
    return out


monitor = get_monitor()
advisor = get_advisor()
raw = get_stream()
engines = sorted(raw["engine"].unique().tolist())

engine_id = st.sidebar.selectbox("Engine ID", engines)
readings = list(stream_cycles(raw, engine_id))

if st.session_state.get("m_engine") != engine_id:
    if "m_engine" in st.session_state:
        clear_engine(monitor, advisor, st.session_state["m_engine"])
    clear_engine(monitor, advisor, engine_id)
    st.session_state.m_engine = engine_id
    st.session_state.m_results = []
    st.session_state.m_pos = 0

b1, b2, b3, b4 = st.sidebar.columns(4)
if b1.button("Step"):
    if st.session_state.m_pos < len(readings):
        st.session_state.m_results.append(advance(monitor, advisor, readings[st.session_state.m_pos]))
        st.session_state.m_pos += 1
if b2.button("+10"):
    for _ in range(10):
        if st.session_state.m_pos < len(readings):
            st.session_state.m_results.append(advance(monitor, advisor, readings[st.session_state.m_pos]))
            st.session_state.m_pos += 1
if b3.button("To end"):
    while st.session_state.m_pos < len(readings):
        st.session_state.m_results.append(advance(monitor, advisor, readings[st.session_state.m_pos]))
        st.session_state.m_pos += 1
if b4.button("Reset"):
    clear_engine(monitor, advisor, engine_id)
    st.session_state.m_results = []
    st.session_state.m_pos = 0

st.sidebar.progress(st.session_state.m_pos / len(readings),
                    text=f"Cycle {st.session_state.m_pos} of {len(readings)}")

results = st.session_state.m_results
if not results:
    st.info("Press Step, +10 or To end in the sidebar to start the stream.")
    st.stop()

r = results[-1]
rec = r["recommendation"]

st.markdown(
    f"<div style='padding:22px;border-radius:10px;background:{COLORS[rec]};color:white;"
    f"text-align:center'><div style='font-size:14px'>Maintenance recommendation</div>"
    f"<div style='font-size:38px;font-weight:700'>{rec}</div>"
    f"<div style='font-size:16px'>{r['action']}</div></div>",
    unsafe_allow_html=True,
)
if r.get("pending"):
    st.caption(f"Pending change to '{r['pending']}': held {r['pending_count']} of {HOLD} cycles.")

c = st.columns(5)
c[0].metric("Engine / Cycle", f"{r['engine']} / {r['cycle']}")
c[1].metric("Predicted RUL", "-" if r["pred_rul"] is None else f"{r['pred_rul']:.1f}")
c[2].metric("Health class", r["health_class"] or "-")
c[3].metric("Risk level", r["risk"] or "-")
c[4].metric("Anomaly status", r["anomaly_status"])

st.subheader("Why this recommendation")
for reason in r["reasons"]:
    st.write(f"- {reason}")

hist = pd.DataFrame(results)
hist["level"] = hist["recommendation"].map(lambda x: LEVEL_NUM.get(x))
hist["pred_rul"] = pd.to_numeric(hist["pred_rul"], errors="coerce")

st.subheader("Recommendation across cycles")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["level"], mode="lines+markers",
                         line=dict(shape="hv", color="#444"), marker=dict(size=4),
                         name="Recommendation"))
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["pred_rul"], mode="lines",
                         line=dict(color="#1f77b4", width=1), name="Predicted RUL", yaxis="y2"))
fig.update_layout(
    height=380, xaxis_title="Cycle",
    yaxis=dict(tickmode="array", tickvals=list(range(4)), ticktext=LEVELS, range=[-0.2, 3.2]),
    yaxis2=dict(title="Predicted RUL", overlaying="y", side="right"),
    legend=dict(orientation="h", y=-0.2),
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Recommendation changes")
changes, last = [], None
for row in results:
    if row["recommendation"] != last:
        changes.append(f"Cycle {row['cycle']}: {row['recommendation']}")
        last = row["recommendation"]
for line in reversed(changes):
    st.write(line)

st.caption(
    f"Rules combine predicted RUL, health class, risk level and anomaly status. A change of level "
    f"must hold {HOLD} cycles before it applies, except Immediate maintenance, which applies at once. "
    "RUL values come from a model trained on all 100 engines, so they are training-set fit."
)