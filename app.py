import streamlit as st

st.set_page_config(page_title="AeroGuard", page_icon="🛩️", layout="wide")

st.title("AeroGuard 🛩️")
st.subheader("Aircraft engine failure prediction and predictive maintenance")
st.write(
    "AeroGuard reads engine sensor data and cycle counts to estimate Remaining Useful Life (RUL), "
    "spot abnormal sensors, score engine health and recommend maintenance. "
    "Pick a page below or from the sidebar."
)

pages = [
    ("pages/Risk_Detection.py", "Engine Failure Risk", "Normal, Warning or Critical risk, RUL and maintenance alert for any engine."),
    ("pages/Anomaly_Detection.py", "Sensor Anomaly Detection", "Finds the abnormal sensor and shows anomaly status and engine condition."),
    ("pages/RUL_Trend.py", "RUL Trend", "Improved RUL model compared with the original, with the trend across cycles."),
    ("pages/Health_Score.py", "Engine Health Score", "Health score from RUL, sensors and wear: Healthy, Monitor, Warning or Critical."),
    ("pages/Monitoring.py", "Real-Time Monitoring", "Streams an engine cycle by cycle and updates RUL, health, risk and alerts."),
    ("pages/Maintenance_Advisor.py", "Maintenance Advisor", "Decides whether maintenance is needed and explains why."),
]

left, right = st.columns(2)
for i, (path, label, desc) in enumerate(pages):
    with (left if i % 2 == 0 else right):
        st.page_link(path, label=label)
        st.caption(desc)

st.divider()
st.caption("Data: NASA C-MAPSS turbofan dataset. To retrain the models, run train_models.py and rul_v2.py from a terminal.")
