import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, mean_absolute_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

df = pd.read_csv(os.path.join(BASE, "data", "test_FD001_descriptive.csv"))
hpc = "HPC outlet temperature (°R)"
lpc = "LPC outlet temperature (°R)"
df["temperature_difference"] = df[hpc] - df[lpc]
df["HPC_temperature_rolling_mean"] = (
    df.groupby("engine")[hpc].transform(lambda x: x.rolling(3).mean())
)
df = df.dropna(subset=["HPC_temperature_rolling_mean"]).reset_index(drop=True)

def risk_class(rul):
    if rul <= 30:
        return "Critical"
    if rul <= 80:
        return "Warning"
    return "Normal"

df["risk_class"] = df["RUL"].apply(risk_class)

gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr, te = next(gss.split(df, groups=df["engine"]))
train_df, test_df = df.iloc[tr], df.iloc[te]

clf = RandomForestClassifier(
    n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
)
clf.fit(train_df[cols], train_df["risk_class"])

reg = GradientBoostingRegressor(random_state=42)
reg.fit(train_df[cols], train_df["RUL"])

print(classification_report(test_df["risk_class"], clf.predict(test_df[cols])))
pred = reg.predict(test_df[cols])
print("RUL MAE:", round(mean_absolute_error(test_df["RUL"], pred), 2),
      " R2:", round(r2_score(test_df["RUL"], pred), 3))

joblib.dump(clf, os.path.join(MODEL_DIR, "risk_classifier.pkl"))
joblib.dump(reg, os.path.join(MODEL_DIR, "rul_regressor.pkl"))
print("Test engines (not used in training):", sorted(test_df["engine"].unique().tolist()))
print("Models saved.")