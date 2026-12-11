import os
import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")

ALERTS = {
    "Normal":   "No action needed. Continue routine monitoring.",
    "Warning":  "Schedule an inspection at the next maintenance window.",
    "Critical": "Immediate maintenance required. Ground the engine for inspection.",
}

def load_models():
    clf = joblib.load(os.path.join(MODEL_DIR, "risk_classifier.pkl"))
    reg = joblib.load(os.path.join(MODEL_DIR, "rul_regressor.pkl"))
    cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    return clf, reg, cols

def load_engine_data(fd="FD001"):
    df = pd.read_csv(os.path.join(DATA_DIR, f"test_{fd}_descriptive.csv"))
    hpc = "HPC outlet temperature (°R)"
    lpc = "LPC outlet temperature (°R)"
    df["temperature_difference"] = df[hpc] - df[lpc]
    df["HPC_temperature_rolling_mean"] = (
        df.groupby("engine")[hpc].transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    return df

def predict_engine_risk(df, engine_id, clf, reg, cols, cycle=None):
    eng = df[df["engine"] == engine_id].sort_values("cycle")
    row = eng.iloc[[-1]] if cycle is None else eng[eng["cycle"] == cycle]
    X = row[cols]
    risk = clf.predict(X)[0]
    proba = {c: float(p) for c, p in zip(clf.classes_, clf.predict_proba(X)[0])}
    rul = float(max(0, reg.predict(X)[0]))
    return {
        "engine": int(engine_id), "cycle": int(row["cycle"].iloc[0]),
        "risk": risk, "probabilities": proba,
        "predicted_rul": round(rul, 1), "alert": ALERTS[risk],
    }

def risk_history(df, engine_id, clf, reg, cols):
    eng = df[df["engine"] == engine_id].sort_values("cycle").copy()
    eng["pred_rul"] = np.maximum(0, reg.predict(eng[cols]))
    eng["risk"] = clf.predict(eng[cols])
    return eng[["cycle", "pred_rul", "risk"]]