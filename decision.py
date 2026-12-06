"""Decision layer: MQI (0-100), freshness score, suitability (Review II, slide 16)."""
import numpy as np

IDEAL = {  # parameter: (ideal_low, ideal_high, tolerance_beyond_range)
    "pH": (6.55, 6.85, 0.5), "Temperature": (2, 10, 15), "TDS": (2200, 2600, 900),
    "EC": (4.4, 5.3, 1.0), "Turbidity": (2150, 2650, 800),
    "Density": (1.0270, 1.0330, 0.004), "Fat": (3.5, 5.0, 1.2), "SNF": (8.3, 9.0, 1.0),
}
WEIGHTS = {"pH": 18, "Temperature": 8, "TDS": 6, "EC": 10, "Turbidity": 8,
           "Density": 18, "Fat": 14, "SNF": 18}

# Prototype prioritization weights. These are not clinical probabilities or
# exposure limits; they only make the dashboard's group scores visibly differ.
ADULTERANT_CONCERN = {
    "water": 0.20, "sugar_starch": 0.35, "spoiled": 0.65,
    "urea": 0.75, "detergent": 0.85,
}
GROUP_SENSITIVITY = {"infants": 1.25, "patients": 1.15, "adults": 1.0}

def group_risk_scores(adulteration_risk, adulterant_probabilities):
    """Return prototype relative-concern scores (0-100), not health probabilities.

    `adulterant_probabilities` is the model's class distribution. The pure class
    is omitted and the remaining classes are normalized before applying the
    explicit placeholder concern weights above.
    """
    if isinstance(adulterant_probabilities, str):
        adulterant_probabilities = {adulterant_probabilities: 1.0}
    adulterants = {k: max(float(v), 0.0) for k, v in adulterant_probabilities.items()
                   if k != "pure" and k in ADULTERANT_CONCERN}
    total = sum(adulterants.values())
    if total <= 0:
        return {group: 0.0 for group in GROUP_SENSITIVITY}
    expected_concern = sum((p / total) * ADULTERANT_CONCERN[k]
                           for k, p in adulterants.items())
    likelihood = float(np.clip(adulteration_risk, 0, 1))
    return {group: round(float(np.clip(100 * likelihood * expected_concern * factor, 0, 100)), 1)
            for group, factor in GROUP_SENSITIVITY.items()}

def group_suitability_scores(mqi_score, freshness_score, group_risks):
    """Conservative prototype screening indices, not consumption probabilities."""
    base = min(float(np.clip(mqi_score, 0, 100)), float(np.clip(freshness_score, 0, 100)))
    return {group: round(float(np.clip(base * (1 - float(group_risks.get(group, 0)) / 100), 0, 100)), 1)
            for group in GROUP_SENSITIVITY}

def param_status(name, v):
    lo, hi, _ = IDEAL[name]
    return "low" if v < lo else "high" if v > hi else "ok"

def rule_score(r):
    """Weighted closeness of every parameter to its ideal band (0-100)."""
    tot = 0.0
    for k, w in WEIGHTS.items():
        lo, hi, tol = IDEAL[k]
        v = r[k]
        d = 0 if lo <= v <= hi else (lo - v if v < lo else v - hi)
        tot += w * (1 - min(d / tol, 1))
    return tot / sum(WEIGHTS.values()) * 100

def mqi(r, proba_grade, adulteration_risk):
    """Milk Quality Index = 50% rules + 30% ML grade + 20% (1 - adulteration risk)."""
    ml = 100 * (proba_grade.get("High", 0) + 0.5 * proba_grade.get("Medium", 0))
    s = 0.5 * rule_score(r) + 0.3 * ml + 0.2 * 100 * (1 - adulteration_risk)
    return float(np.clip(s, 0, 100))

def freshness(r):
    """Freshness from acidity (pH), temperature and EC drift (lactic-acid build-up)."""
    f = 100.0
    f -= max(6.65 - r["pH"], 0) / 0.6 * 60            # souring
    f -= max(r["Temperature"] - 8, 0) / 20 * 25       # warm storage
    f -= max(r["EC"] - 5.2, 0) / 1.0 * 15
    f = float(np.clip(f, 0, 100))
    label = "Fresh" if f >= 80 else "Acceptable" if f >= 60 else "Ageing" if f >= 35 else "Spoiled"
    return f, label

def suitability(m, fresh_label, adulteration_risk):
    if adulteration_risk >= 0.6 or fresh_label == "Spoiled" or m < 40:
        return "Screen flagged — do not consume; confirm with a laboratory"
    if m >= 80 and fresh_label == "Fresh" and adulteration_risk < 0.2:
        return "No issue flagged by prototype screening; this does not certify safety"
    return "Not cleared by prototype screening; confirm with a laboratory before use"
