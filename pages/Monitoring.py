import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from stream_monitor import EngineMonitor, load_stream, stream_cycles

st.set_page_config(page_title="Real-Time Monitoring", layout="wide")
st.title("Real-Time Engine Monitoring")

COLORS = {"Healthy": "#2e9e5b", "Monitor": "#7fbf3f", "Warning": "#e69f00",
          "Critical": "#d33f3f", "Warming up": "#555555"}


@st.cache_resource
def get_monitor():
    return EngineMonitor("FD001")


@st.cache_data
def get_stream():
    return load_stream("FD001")


def reset_engine(monitor, e):
    """Clear all stored state for one engine so its stream starts from cycle 1."""
    monitor.buf.pop(e, None)
    monitor.base_rows.pop(e, None)
    monitor.base_stats.pop(e, None)
    monitor.last_class.pop(e, None)
    monitor.alerts = [a for a in monitor.alerts if not a.startswith(f"Engine {e},")]


def reset_session(monitor, e):
    reset_engine(monitor, e)
    st.session_state.results = []
    st.session_state.pos = 0


monitor = get_monitor()
raw = get_stream()
engines = sorted(raw["engine"].unique().tolist())

engine_id = st.sidebar.selectbox("Engine ID", engines)
readings = list(stream_cycles(raw, engine_id))

# When the engine changes, clear the old engine and the new one so both start fresh
if st.session_state.get("engine") != engine_id:
    if "engine" in st.session_state:
        reset_engine(monitor, st.session_state["engine"])
    reset_engine(monitor, engine_id)
    st.session_state.engine = engine_id
    st.session_state.results = []
    st.session_state.pos = 0

c1, c2, c3 = st.sidebar.columns(3)
if c1.button("Step"):
    if st.session_state.pos < len(readings):
        st.session_state.results.append(monitor.process(readings[st.session_state.pos]))
        st.session_state.pos += 1
if c2.button("Play 10"):
    for _ in range(10):
        if st.session_state.pos < len(readings):
            st.session_state.results.append(monitor.process(readings[st.session_state.pos]))
            st.session_state.pos += 1
if c3.button("Reset"):
    reset_session(monitor, engine_id)

st.sidebar.progress(st.session_state.pos / len(readings),
                    text=f"Cycle {st.session_state.pos} of {len(readings)}")

results = st.session_state.results
if not results:
    st.info("Press Step or Play 10 in the sidebar to start the stream.")
    st.stop()

r = results[-1]
status = r["anomaly_status"]
hcls = r["health_class"] or "Warming up"

cards = st.columns(4)
cards[0].markdown(
    f"<div style='padding:16px;border-radius:10px;background:{COLORS[hcls]};color:white;"
    f"text-align:center'><div style='font-size:13px'>Engine health</div>"
    f"<div style='font-size:30px;font-weight:700'>{hcls}</div></div>",
    unsafe_allow_html=True,
)
cards[1].metric("Anomaly status", status, r.get("abnormal_sensor") or "none")
cards[2].metric("Predicted RUL", "-" if r["pred_rul"] is None else f"{r['pred_rul']:.1f}")
cards[3].metric("Health score", "-" if r.get("health") is None else f"{r['health']:.1f}")

st.markdown(f"**Alert:** {r['alert']}")
if r.get("rul_override"):
    st.warning("The predicted RUL is lower than the score alone suggests, so the class was raised.")

hist = pd.DataFrame(results).reindex(columns=["cycle", "anomaly_status", "pred_rul", "health", "health_class", "true_rul_for_checking"])
hist["pred_rul"] = pd.to_numeric(hist["pred_rul"], errors="coerce")
hist["health"] = pd.to_numeric(hist["health"], errors="coerce")

st.subheader("Live history")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["pred_rul"], mode="lines",
                         name="Predicted RUL", line=dict(color="#1f77b4")))
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["health"], mode="lines",
                         name="Health score", line=dict(color="#2e9e5b"), yaxis="y2"))
fig.add_trace(go.Scatter(x=hist["cycle"], y=hist["true_rul_for_checking"].clip(upper=125),
                         mode="lines", name="True RUL (capped, for checking)",
                         line=dict(color="black", dash="dot")))
fig.update_layout(height=380, xaxis_title="Cycle", yaxis_title="RUL (cycles)",
                  yaxis2=dict(title="Health score", overlaying="y", side="right", range=[0, 105]),
                  legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns([1, 1])
with left:
    st.subheader("Alert log")
    log = [a for a in monitor.alerts if a.startswith(f"Engine {engine_id},")]
    if log:
        for line in reversed(log[-10:]):
            st.write(line)
    else:
        st.write("No health-class changes yet.")

with right:
    st.subheader("Latest readings")
    table = hist[["cycle", "anomaly_status", "pred_rul", "health", "health_class"]].tail(10)
    st.dataframe(table.iloc[::-1], hide_index=True, use_container_width=True)

st.caption(
    "The stream is replayed from the test data. The RUL model was trained on all 100 engines, "
    "so the RUL values are training-set fit. Anomaly baselines are built causally from each "
    "engine's first 30 cycles."
)