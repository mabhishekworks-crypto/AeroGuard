import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from anomaly_engine import build_detector, sensor_anomaly, status_history, Z_LIMIT, BASELINE
from risk_engine import load_models, load_engine_data, predict_engine_risk

st.set_page_config(page_title="Sensor Anomaly Detection", layout="wide")
st.title("Sensor Anomaly Detection")


@st.cache_resource
def get_detector():
    return build_detector("FD001")


@st.cache_resource
def get_risk():
    clf, reg, cols = load_models()
    return clf, reg, cols, load_engine_data("FD001")


raw, Z, test_engines = get_detector()
clf, reg, cols, risk_df = get_risk()

engines = sorted(raw["engine"].unique().tolist())
engine_id = st.sidebar.selectbox("Engine ID", engines)
hist = status_history(raw, engine_id)
cycle = st.sidebar.slider("Cycle", int(hist["cycle"].min()), int(hist["cycle"].max()),
                          int(hist["cycle"].max()))
with st.sidebar.expander("Engines the detector never saw"):
    st.write(test_engines)

res = sensor_anomaly(raw, Z, engine_id, cycle=cycle)
risk = predict_engine_risk(risk_df, engine_id, clf, reg, cols, cycle=cycle)

S_COL = {"Normal": "#2e9e5b", "Suspect": "#e69f00", "Anomalous": "#d33f3f"}
R_COL = {"Normal": "#2e9e5b", "Warning": "#e69f00", "Critical": "#d33f3f"}

c1, c2, c3 = st.columns(3)
c1.markdown(
    f"<div style='padding:18px;border-radius:10px;background:{S_COL[res['status']]};"
    f"color:white;text-align:center'><div style='font-size:14px'>Anomaly status</div>"
    f"<div style='font-size:34px;font-weight:700'>{res['status']}</div></div>",
    unsafe_allow_html=True,
)
c2.markdown(
    f"<div style='padding:18px;border-radius:10px;background:{R_COL[risk['risk']]};"
    f"color:white;text-align:center'><div style='font-size:14px'>Current engine condition</div>"
    f"<div style='font-size:34px;font-weight:700'>{risk['risk']}</div></div>",
    unsafe_allow_html=True,
)
c3.metric("Engine / Cycle", f"{res['engine']} / {res['cycle']}")

if cycle <= BASELINE:
    st.info(f"Cycles 1 to {BASELINE} are this engine's baseline period, so anomaly checks are not meaningful here.")

if res["status"] == "Normal":
    st.success("All sensors are within their normal range for this engine.")
else:
    msg = (f"Abnormal sensor: **{res['abnormal_sensor']}** "
           f"({res['z_score']} standard deviations from its baseline)")
    if res["status"] == "Anomalous":
        st.error(msg)
    else:
        st.warning(msg + ". Early drift detected: the combined sensor pattern is unusual, "
                         "but no single sensor is over the limit.")