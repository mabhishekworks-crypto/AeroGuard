import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit

from rul_v2 import load_rul_v2, SENSORS, HPC, LPC
from risk_engine import load_models
from health_score import health_score

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")

BASELINE = 30
Z_LIMIT = 4
META = ["engine", "cycle", "RUL"]
WEAK = ["bypass-duct pressure (psia)", "Bleed Enthalpy"]
HEALTH_ALERT = {
    "Healthy": "No action needed. Continue routine monitoring.",
    "Monitor": "Keep watching this engine. Review at the next scheduled check.",
    "Warning": "Schedule an inspection at the next maintenance window.",
    "Critical": "Immediate maintenance required. Ground the engine for inspection.",
}


def load_stream(fd="FD001"):
    """Load the test data in time order."""
    raw = pd.read_csv(os.path.join(DATA_DIR, f"test_{fd}_descriptive.csv"))
    return raw.sort_values(["engine", "cycle"]).reset_index(drop=True)


def stream_cycles(raw, engine_id):
    """Yield one reading at a time, as if the engine were reporting live."""
    eng = raw[raw["engine"] == engine_id]
    for _, row in eng.iterrows():
        r = row.to_dict()
        r["engine"] = int(r["engine"])
        r["cycle"] = int(r["cycle"])
        yield r


def _zscores(rows, base, check):
    eng = rows["engine"].values
    bm = base.xs("mean", axis=1, level=1).loc[eng].values
    bs = base.xs("std", axis=1, level=1).loc[eng].values.clip(min=1e-6)
    return pd.DataFrame((rows[check].values - bm) / bs, columns=check, index=rows.index)


def fit_isolation_forest(raw):
    """Same training as Task 2. The forest is fitted once on the training engines."""
    sensors = [c for c in raw.columns if c not in META and not c.startswith("op_setting")]
    usable = [c for c in sensors if raw[c].std() > 1e-6]
    check = [s for s in usable if s not in WEAK]
    base = raw[raw["cycle"] <= BASELINE].groupby("engine")[check].agg(["mean", "std"])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, _ = next(gss.split(raw, groups=raw["engine"]))
    train_rows = raw.iloc[tr]
    healthy = train_rows[train_rows["cycle"] <= 60]
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(_zscores(healthy, base, check))
    return check, iso


class EngineMonitor:
    def __init__(self, fd="FD001"):
        self.check, self.iso = fit_isolation_forest(load_stream(fd))
        self.rul_model, self.rul_features = load_rul_v2()
        self.clf, _, self.t1_cols = load_models()
        self.buf = {}          # last 6 readings per engine
        self.base_rows = {}    # first 30 readings per engine, keyed by cycle
        self.base_stats = {}   # baseline mean and std per engine, fixed after cycle 30
        self.last_class = {}
        self.alerts = []       # alert log

    def _features(self, engine, reading):
        buf = self.buf.setdefault(engine, [])
        buf.append(reading)
        del buf[:-6]
        hist = pd.DataFrame(buf)
        n = len(hist)

        feat = {"cycle": reading["cycle"]}
        for s in SENSORS:
            feat[s] = reading[s]
        feat["temperature_difference"] = reading[HPC] - reading[LPC]
        feat["HPC_temperature_rolling_mean"] = hist[HPC].tail(3).mean() if n >= 3 else np.nan
        for s in SENSORS:
            tail5 = hist[s].tail(5)
            feat[f"{s} mean5"] = tail5.mean()
            feat[f"{s} std5"] = tail5.std() if n >= 2 else 0.0
            feat[f"{s} delta5"] = (hist[s].iloc[-1] - hist[s].iloc[-6]) if n >= 6 else 0.0
        return feat

    def process(self, reading):
        e = int(reading["engine"])
        c = int(reading["cycle"])
        feat = self._features(e, reading)
        out = {"engine": e, "cycle": c, "true_rul_for_checking": int(reading["RUL"])}

        # RUL and risk level
        pred_rul = None
        if not np.isnan(feat["HPC_temperature_rolling_mean"]):
            X = pd.DataFrame([feat])
            pred_rul = float(max(0.0, self.rul_model.predict(X[self.rul_features])[0]))
            out["risk"] = self.clf.predict(X[self.t1_cols])[0]
        else:
            out["risk"] = None
        out["pred_rul"] = round(pred_rul, 1) if pred_rul is not None else None

        # anomaly status (baseline is built causally from the engine's own first 30 cycles)
        if c <= BASELINE:
            self.base_rows.setdefault(e, {})[c] = {s: float(reading[s]) for s in self.check}
        if e not in self.base_stats and c >= BASELINE and len(self.base_rows.get(e, {})) == BASELINE:
            b = pd.DataFrame(list(self.base_rows[e].values()))
            self.base_stats[e] = (b.mean(), b.std().clip(lower=1e-6))

        status = "Warming up"
        if e in self.base_stats:
            mean, std = self.base_stats[e]
            x = pd.Series({s: float(reading[s]) for s in self.check})
            z = (x - mean) / std
            max_abs = float(z.abs().max())
            if max_abs > Z_LIMIT:
                status = "Anomalous"
            elif self.iso.predict(z.to_frame().T)[0] == -1:
                status = "Suspect"
            else:
                status = "Normal"
            out["abnormal_sensor"] = z.abs().idxmax() if status != "Normal" else None
            out["max_z"] = round(max_abs, 1)
        out["anomaly_status"] = status

        # health score and alert
        health_cls = None
        if pred_rul is not None and status in ("Normal", "Suspect", "Anomalous"):
            h = health_score(pred_rul, status, c)
            out["health"] = h["score"]
            health_cls = h["health_class"]
            out["rul_override"] = h["rul_override"]
        out["health_class"] = health_cls
        out["alert"] = HEALTH_ALERT[health_cls] if health_cls else "Waiting for enough readings."

        if health_cls and health_cls != self.last_class.get(e):
            self.alerts.append(f"Engine {e}, cycle {c}: health changed to {health_cls}")
        if health_cls:
            self.last_class[e] = health_cls
        return out


def run_engine(monitor, raw, engine_id):
    """Stream one engine through the monitor and return every result."""
    return [monitor.process(r) for r in stream_cycles(raw, engine_id)]