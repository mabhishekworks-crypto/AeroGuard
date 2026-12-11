# AeroGuard 🛩️

## Aircraft Engine Failure Prediction and Predictive Maintenance

AeroGuard is a Streamlit dashboard that monitors aircraft engine sensor data, predicts Remaining Useful Life (RUL), detects abnormal sensors, scores engine health and recommends maintenance.

## Dashboard pages

| Page | What it does |
|---|---|
| Engine Failure Risk | Normal / Warning / Critical risk, RUL and maintenance alert for any engine |
| Sensor Anomaly Detection | Finds the abnormal sensor, shows anomaly status and engine condition |
| RUL Trend | Improved RUL model (Random Forest with rolling features) compared with the original Gradient Boosting model |
| Engine Health Score | Score from RUL, sensor anomaly status and wear: Healthy, Monitor, Warning, Critical |
| Real-Time Monitoring | Replays an engine cycle by cycle and updates RUL, health, risk and alerts |
| Maintenance Advisor | Decision logic that says whether maintenance is needed and why |

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the command from the folder that contains `app.py` and `pages/`.

## Retraining (optional)

```bash
python train_models.py   # risk classifier + original RUL regressor
python rul_v2.py        # improved RUL model
```

## Project structure

```text
AeroGuard/
├── app.py                  # dashboard home page
├── pages/                  # one file per dashboard page
├── risk_engine.py          # risk classification and RUL
├── anomaly_engine.py       # sensor anomaly detection
├── rul_v2.py               # improved RUL model
├── health_score.py         # health score logic
├── stream_monitor.py       # real-time monitoring
├── maintenance.py          # maintenance decision logic
├── train_models.py         # trains the risk and RUL models
├── models/                 # saved models
├── data/                   # C-MAPSS test_FD001..FD004 CSV files
├── notebook.ipynb
├── requirements.txt
└── README.md
```
