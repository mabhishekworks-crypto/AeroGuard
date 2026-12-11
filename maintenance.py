LEVELS = ["No action", "Monitor closely", "Schedule inspection", "Immediate maintenance"]
LEVEL_NUM = {name: i for i, name in enumerate(LEVELS)}
HOLD = 3  # cycles a change must hold before the recommendation moves

ACTIONS = {
    "No action": "Continue routine monitoring.",
    "Monitor closely": "Review this engine at the next scheduled check and watch the flagged sensors.",
    "Schedule inspection": "Book an inspection at the next maintenance window.",
    "Immediate maintenance": "Ground the engine and start maintenance now.",
}


def raw_level(pred_rul, health_class, risk, status, abnormal_sensor=None, max_z=None):
    """Recommendation for ONE cycle, before the persistence rule. Returns (level, reasons)."""
    level = 0
    reasons = []

    def need(n, text):
        nonlocal level
        level = max(level, n)
        reasons.append(text)

    if pred_rul is not None and pred_rul <= 30:
        need(3, f"Predicted RUL {pred_rul:.1f} is 30 cycles or less")
    if health_class == "Critical":
        need(3, "Engine health class is Critical")
    if risk == "Critical" and status == "Anomalous":
        need(3, "Risk level is Critical and sensors are Anomalous")

    if health_class == "Warning":
        need(2, "Engine health class is Warning")
    if risk == "Warning":
        need(2, "Risk level is Warning")
    if risk == "Critical":
        need(2, "Risk level is Critical")
    if status == "Anomalous":
        sensor = f": {abnormal_sensor}" if abnormal_sensor else ""
        z = f" ({max_z} std from baseline)" if max_z is not None else ""
        need(2, f"Sensor anomaly detected{sensor}{z}")

    if health_class == "Monitor":
        need(1, "Engine health class is Monitor")
    if status == "Suspect":
        need(1, "Combined sensor pattern is unusual (Suspect)")

    if not reasons:
        reasons.append("All indicators are within normal limits")
    return LEVELS[level], reasons


class MaintenanceAdvisor:
    """Applies the persistence rule: a change of level must hold HOLD cycles in a row.
    Immediate maintenance is never delayed."""

    def __init__(self):
        self.state = {}  # engine -> {"current": int, "cand": int, "count": int}

    def reset(self, engine):
        self.state.pop(engine, None)

    def update(self, engine, **kw):
        raw, reasons = raw_level(**kw)
        r = LEVEL_NUM[raw]
        s = self.state.setdefault(engine, {"current": r, "cand": r, "count": 0})

        if r == 3:                       # safety-critical: act at once
            s["current"], s["cand"], s["count"] = 3, 3, 0
        elif r == s["current"]:
            s["cand"], s["count"] = r, 0
        else:
            if r == s["cand"]:
                s["count"] += 1
            else:
                s["cand"], s["count"] = r, 1
            if s["count"] >= HOLD:
                s["current"], s["count"] = r, 0

        final = LEVELS[s["current"]]
        return {
            "recommendation": final,
            "action": ACTIONS[final],
            "reasons": reasons,
            "instant_level": raw,
            "pending": LEVELS[s["cand"]] if s["cand"] != s["current"] else None,
            "pending_count": s["count"] if s["cand"] != s["current"] else 0,
        }