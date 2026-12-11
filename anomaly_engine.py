import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")

BASELINE = 30   # first 30 cycles = each engine's healthy baseline
Z_LIMIT = 4     # a sensor is flagged above 4 standard deviations
META = ["engine", "cycle", "RUL"]
WEAK = ["bypass-duct pressure (psia)", "Bleed Enthalpy"]


def build_detector(fd="FD001"):
    raw = pd.read_csv(os.path.join(DATA_DIR, f"test_{fd}_descriptive.csv"))
    raw = raw.sort_values(["engine", "cycle"]).reset_index(drop=True)

    sensors = [c for c in raw.columns if c not in META and not c.startswith("op_setting")]
    usable = [c for c in sensors if raw[c].std() > 1e-6]
    check = [s for s in usable if s not in WEAK]

    base = raw[raw["cycle"] <= BASELINE].groupby("engine")[check].agg(["mean", "std"])
    bm = base.xs("mean", axis=1, level=1).loc[raw["engine"]].reset_index(drop=True)
    bs = base.xs("std", axis=1, level=1).loc[raw["engine"]].reset_index(drop=True).clip(lower=1e-6)
    Z = (raw[check] - bm) / bs

    raw["max_abs_z"] = Z.abs().max(axis=1)
    raw["worst_sensor"] = Z.abs().idxmax(axis=1)
    raw["flagged"] = raw["max_abs_z"] > Z_LIMIT

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, te = next(gss.split(raw, groups=raw["engine"]))
    train_rows = raw.iloc[tr]
    healthy_idx = train_rows.index[train_rows["cycle"] <= 60]

    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(Z.loc[healthy_idx])
    raw["iso_score"] = iso.decision_function(Z)
    raw["iso_flag"] = iso.predict(Z) == -1

    raw["anomaly_status"] = np.where(
        raw["flagged"], "Anomalous", np.where(raw["iso_flag"], "Suspect", "Normal")
    )
    test_engines = sorted(raw.iloc[te]["engine"].unique().tolist())
    return raw, Z, test_engines


def sensor_anomaly(raw, Z, engine_id, cycle=None, top_n=3):
    e = raw[raw["engine"] == engine_id].sort_values("cycle")
    row = e.iloc[[-1]] if cycle is None else e[e["cycle"] == cycle]
    z = Z.loc[row.index[0]].abs().sort_values(ascending=False)
    status = row["anomaly_status"].iloc[0]
    return {
        "engine": int(engine_id),
        "cycle": int(row["cycle"].iloc[0]),
        "status": status,
        "abnormal_sensor": z.index[0] if status != "Normal" else None,
        "z_score": round(float(z.iloc[0]), 1),
        "top_sensors": {k: round(float(v), 1) for k, v in z.head(top_n).items()},
        "z_all": {k: float(v) for k, v in z.items()},
        "iso_score": round(float(row["iso_score"].iloc[0]), 3),
    }


def status_history(raw, engine_id):
    return raw[raw["engine"] == engine_id].sort_values("cycle")