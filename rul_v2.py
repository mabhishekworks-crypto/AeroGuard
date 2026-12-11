import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")

HPC = "HPC outlet temperature (°R)"
LPC = "LPC outlet temperature (°R)"

SENSORS = [
    LPC, HPC, "LPT outlet temperature (°R)", "bypass-duct pressure (psia)",
    "HPC outlet pressure (psia)", "Physical fan speed (rpm)",
    "Physical core speed (rpm)", "HPC outlet Static pressure (psia)",
    "Ratio of fuel flow to Ps30 (pps/psia)", "Corrected fan speed (rpm)",
    "Corrected core speed (rpm)", "Bypass Ratio", "Bleed Enthalpy",
    "High-pressure turbines Cool air flow", "Low-pressure turbines Cool air flow",
]
BASE_FEATURES = ["cycle"] + SENSORS + ["temperature_difference", "HPC_temperature_rolling_mean"]


def build_features(df):
    """Same features as the Kaggle run. Uses only past readings for every engine."""
    df = df.sort_values(["engine", "cycle"]).reset_index(drop=True)
    df["temperature_difference"] = df[HPC] - df[LPC]
    df["HPC_temperature_rolling_mean"] = (
        df.groupby("engine")[HPC].transform(lambda x: x.rolling(3).mean())
    )

    new_feats = []
    for s in SENSORS:
        g = df.groupby("engine")[s]
        df[f"{s} mean5"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{s} std5"] = g.transform(lambda x: x.rolling(5, min_periods=2).std()).fillna(0)
        df[f"{s} delta5"] = g.transform(lambda x: x - x.shift(5)).fillna(0)
        new_feats += [f"{s} mean5", f"{s} std5", f"{s} delta5"]

    # drop the first two cycles of each engine, which have no 3-cycle mean
    df = df.dropna(subset=["HPC_temperature_rolling_mean"]).reset_index(drop=True)
    return df, BASE_FEATURES + new_feats


def train_and_save():
    raw = pd.read_csv(os.path.join(DATA_DIR, "test_FD001_descriptive.csv"))
    df, features = build_features(raw)

    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3,
                                  n_jobs=-1, random_state=42)
    model.fit(df[features], df["RUL"])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "rul_rf_v2.pkl"))
    joblib.dump(features, os.path.join(MODEL_DIR, "rul_rf_v2_features.pkl"))
    print("saved", len(features), "features")
    print(features[-6:])


def load_rul_v2():
    model = joblib.load(os.path.join(MODEL_DIR, "rul_rf_v2.pkl"))
    features = joblib.load(os.path.join(MODEL_DIR, "rul_rf_v2_features.pkl"))
    return model, features


def rul_trend(df, engine_id, model, features):
    """RUL prediction at every cycle of one engine (df comes from build_features)."""
    eng = df[df["engine"] == engine_id].sort_values("cycle").copy()
    eng["pred_rul"] = model.predict(eng[features]).clip(min=0)
    return eng[["cycle", "RUL", "pred_rul"]]


if __name__ == "__main__":
    train_and_save()