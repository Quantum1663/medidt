"""Turns a patient record into forecasts, using the trained models and the twin."""

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .simulate import BINARY, FEATURES, MODIFIABLE
from .train import ARTIFACTS, encode, train
from .twin import MAX_DAYS, update_twin

LABELS = {
    "procedure": "Procedure", "age": "Age", "bmi": "BMI", "severity": "Severity",
    "daily_steps": "Daily steps", "sleep_hours": "Sleep hours", "sleep_quality": "Sleep quality",
    "resting_hr": "Resting heart rate", "systolic_bp": "Systolic blood pressure", "spo2": "Oxygen saturation",
    "pain": "Pain", "baseline_index": "Starting recovery score", "male": "Sex", "smoker": "Smoking",
    "diabetes": "Diabetes", "hypertension": "Hypertension", "copd": "COPD",
    "heart_failure": "Heart failure", "ckd": "Kidney disease",
}  # fmt: skip


@lru_cache
def models():
    if not (ARTIFACTS / "models.joblib").exists():
        train()
    return joblib.load(ARTIFACTS / "models.joblib")


@lru_cache
def model_metrics():
    models()
    return json.loads((ARTIFACTS / "metrics.json").read_text())


def _row(patient, changes=None):
    record = {f: getattr(patient, f) for f in FEATURES} | (changes or {})
    return encode(pd.DataFrame([record]))


def _model_days(patient, changes=None) -> float:
    return float(np.exp(models()["forecaster"].predict(_row(patient, changes))[0]))


def _label(patient, feature):
    """Name a condition the patient does not have as its absence, e.g. "No diabetes"."""
    label = LABELS[feature]
    if feature in BINARY and feature != "male" and not getattr(patient, feature):
        return "Non-smoker" if feature == "smoker" else f"No {label if label.isupper() else label.lower()}"
    return label


def _drivers(patient, days, top=6):
    """Each factor's share of the forecast, from exact tree SHAP values."""
    forecaster = models()["forecaster"]
    shares = forecaster.predict(_row(patient), pred_contrib=True)[0][:-1]
    order = np.argsort(-np.abs(shares))[:top]
    return [
        {
            "feature": FEATURES[i],
            "label": _label(patient, FEATURES[i]),
            # Days that would be gained or lost if this factor were average.
            "days": round(days * (1 - float(np.exp(-shares[i]))), 1),
        }
        for i in order
    ]


def _estimate(post, today=0.0, speed=1.0):
    def shift(days):
        return days if days <= today else today + (days - today) / speed

    low, mid, high = (round(shift(post.quantile(q)), 1) for q in (0.1, 0.5, 0.9))
    return {"days": mid, "low": low, "high": high}


def _twins(patient):
    log_sd = models()["log_sd"]
    days = _model_days(patient)
    readings = [(o.day, o.recovery_index) for o in patient.observations]
    prior = update_twin(days, log_sd, patient.baseline_index)
    return prior, update_twin(days, log_sd, patient.baseline_index, readings), readings


def _day_grid(last_day, points=90):
    last = int(min(MAX_DAYS, np.ceil(last_day)))
    return np.arange(0, last + 1, max(1, int(np.ceil(last / points))))


def forecast(patient, daily=False):
    prior, post, readings = _twins(patient)
    original, current = _estimate(prior), _estimate(post)
    today = readings[-1][0] if readings else 0
    horizon = max(current["high"] * 1.1, original["days"] * 1.1, today + 1)
    days = _day_grid(horizon, points=MAX_DAYS if daily else 90)
    band = post.band(days)
    first = prior.band(days, qs=(0.5,))[:, 0]
    status = "no_data"
    if readings:
        low, high = prior.band([today], qs=(0.1, 0.9))[0]
        latest = readings[-1][1]
        status = "behind" if latest < low else "ahead" if latest > high else "on_track"
    risk = float(models()["risk"].predict_proba(_row(patient))[0, 1])
    return {
        "today": today,
        "status": status,
        "original": original,
        "current": current,
        "risk": {
            "probability": round(risk, 3),
            "band": "high" if risk >= 0.2 else "moderate" if risk >= 0.08 else "low",
        },
        "trajectory": [
            {"day": int(d), "original": round(float(o), 1), "low": round(float(lo), 1),
             "mid": round(float(mid), 1), "high": round(float(hi), 1)}
            for d, o, (lo, mid, hi) in zip(days, first, band, strict=True)
        ],
        "observations": [{"day": d, "recovery_index": v} for d, v in readings],
        "drivers": _drivers(patient, original["days"]),
    }  # fmt: skip


def what_if(patient, changes):
    """Forecast with some lifestyle factors changed from today onwards."""
    unknown = set(changes) - set(MODIFIABLE)
    if unknown:
        raise ValueError(f"Cannot simulate a change to: {', '.join(sorted(unknown))}")
    _, post, readings = _twins(patient)
    today = readings[-1][0] if readings else 0
    # The model supplies the relative effect; it applies only to the time still to come.
    speed = _model_days(patient) / _model_days(patient, changes)
    baseline, scenario = _estimate(post), _estimate(post, today, speed)
    days = _day_grid(max(baseline["high"], scenario["high"], today + 1) * 1.1)
    mid = post.band(days, qs=(0.5,), today=today, speed=speed)[:, 0]
    ranges = models()["ranges"]
    return {
        "today": today,
        "changes": changes,
        "baseline": baseline,
        "scenario": scenario,
        "days_saved": round(baseline["days"] - scenario["days"], 1),
        "trajectory": [{"day": int(d), "mid": round(float(v), 1)} for d, v in zip(days, mid, strict=True)],
        "warnings": [
            f"{LABELS[f]} of {v:g} is outside the range the model was trained on "
            f"({ranges[f][0]:g} to {ranges[f][1]:g}), so this result is unreliable."
            for f, v in changes.items()
            if not ranges[f][0] <= v <= ranges[f][1]
        ],
    }
