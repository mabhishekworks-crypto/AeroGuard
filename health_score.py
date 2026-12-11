WEIGHTS = {"rul": 0.5, "anomaly": 0.3, "wear": 0.2}
CAP = 125
WEAR_LIMIT = 300
ANOMALY_SCORE = {"Normal": 100, "Suspect": 60, "Anomalous": 20}
SEV = {"Healthy": 0, "Monitor": 1, "Warning": 2, "Critical": 3}
INV = {v: k for k, v in SEV.items()}


def score_class(s):
    if s >= 75:
        return "Healthy"
    if s >= 50:
        return "Monitor"
    if s >= 25:
        return "Warning"
    return "Critical"


def rul_class(r):
    if r >= 80:
        return "Healthy"
    if r >= 50:
        return "Monitor"
    if r >= 25:
        return "Warning"
    return "Critical"


def health_score(pred_rul, anomaly_status, cycle):
    """Health of one engine at one cycle. Inputs come from Task 3 and Task 2."""
    rul_score = max(0.0, min(float(pred_rul), CAP)) / CAP * 100
    anomaly_score = ANOMALY_SCORE[anomaly_status]
    wear_score = max(0.0, min(1 - cycle / WEAR_LIMIT, 1.0)) * 100

    score = (WEIGHTS["rul"] * rul_score
             + WEIGHTS["anomaly"] * anomaly_score
             + WEIGHTS["wear"] * wear_score)

    s_cls = score_class(score)
    r_cls = rul_class(float(pred_rul))
    final = INV[max(SEV[s_cls], SEV[r_cls])]

    return {
        "score": round(score, 1),
        "rul_score": round(rul_score, 1),
        "anomaly_score": anomaly_score,
        "wear_score": round(wear_score, 1),
        "score_class": s_cls,
        "rul_class": r_cls,
        "health_class": final,
        "rul_override": SEV[r_cls] > SEV[s_cls],
    }