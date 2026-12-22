"""Synthetic patient generator.

No real patient data is used anywhere in this project. Every coefficient below is
an illustrative assumption chosen to be directionally plausible. None is a
clinical estimate, so the output must not be used for care decisions.

Because we write the generator, we also know the *true* effect of changing a
patient's steps or sleep. `train.py` uses that to check the what-if feature,
which is impossible with ordinary observational records.
"""

import numpy as np
import pandas as pd

RECOVERED_INDEX = 90.0  # a patient counts as recovered when the index reaches 90/100

# Typical days to recover for a reference patient.
PROCEDURES = {
    "appendectomy": 14,
    "pneumonia": 21,
    "caesarean": 32,
    "hip_replacement": 45,
    "knee_replacement": 50,
    "cardiac_bypass": 60,
}
COMORBIDITIES = ["diabetes", "hypertension", "copd", "heart_failure", "ckd"]
NUMERIC = [
    "age", "bmi", "severity", "daily_steps", "sleep_hours", "sleep_quality",
    "resting_hr", "systolic_bp", "spo2", "pain", "baseline_index",
]  # fmt: skip
BINARY = ["male", "smoker", *COMORBIDITIES]
FEATURES = ["procedure", *NUMERIC, *BINARY]
MODIFIABLE = ["daily_steps", "sleep_hours", "sleep_quality", "pain"]

NOISE_SD = 0.13  # day-to-day luck and everything not modelled, on the log scale
COMPLICATION_DELAY = 1.35
OBS_SD = 2.5  # measurement noise on the 0-100 recovery index
SHAPE_SD = 0.15  # patients differ in how front-loaded their recovery is


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def lifestyle_effect(steps, sleep_hours, sleep_quality, pain):
    """True log-effect of the modifiable factors on recovery time."""
    return (
        -0.28 * (1 - np.exp(-np.asarray(steps) / 3500))  # diminishing returns
        + 0.035 * (np.asarray(sleep_hours) - 7.75) ** 2 / 2  # too little or too much
        - 0.018 * (np.asarray(sleep_quality) - 6)
        + 0.022 * (np.asarray(pain) - 4)
    )


def simulate_patients(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    procedure = rng.choice(list(PROCEDURES), n)
    is_c = procedure == "caesarean"
    older = np.isin(procedure, ["hip_replacement", "knee_replacement", "cardiac_bypass"])
    age = np.where(is_c, rng.normal(30, 5, n), np.where(older, rng.normal(67, 10, n), rng.normal(47, 17, n)))
    age = np.where(is_c, age.clip(18, 45), age.clip(18, 90)).round()
    male = np.where(is_c, 0, rng.random(n) < 0.5).astype(int)
    bmi = rng.normal(27, 4.5, n).clip(16, 48).round(1)
    smoker = (rng.random(n) < 0.18).astype(int)
    a = (age - 55) / 10
    diabetes = (rng.random(n) < _sigmoid(-1.9 + 0.25 * a + 0.09 * (bmi - 27))).astype(int)
    hypertension = (rng.random(n) < _sigmoid(-0.9 + 0.45 * a + 0.05 * (bmi - 27))).astype(int)
    copd = (rng.random(n) < _sigmoid(-3.1 + 0.3 * a + 1.3 * smoker)).astype(int)
    heart_failure = (rng.random(n) < _sigmoid(-3.2 + 0.5 * a + 0.5 * hypertension)).astype(int)
    ckd = (rng.random(n) < _sigmoid(-3.1 + 0.4 * a + 0.7 * diabetes)).astype(int)
    severity = np.clip(np.round(rng.normal(2.7, 1.0, n)), 1, 5).astype(int)

    # Frailty is real but never recorded. It lowers activity AND slows recovery, so
    # it confounds the steps -> recovery relationship the model learns.
    frailty = rng.normal(0, 1, n)

    steps = np.exp(8.25 - 0.12 * a - 0.13 * (severity - 3) - 0.18 * frailty + rng.normal(0, 0.4, n)).clip(
        200, 15000
    )
    pain = (4 + 0.7 * (severity - 3) + rng.normal(0, 1.7, n)).clip(0, 10).round()
    sleep_hours = (7 - 0.12 * (pain - 4) + rng.normal(0, 1.0, n)).clip(3, 11).round(1)
    sleep_quality = (6.2 - 0.3 * (pain - 4) + rng.normal(0, 1.6, n)).clip(1, 10).round()
    resting_hr = 74 + 2 * (severity - 3) + 2.5 * smoker + 1.5 * frailty + rng.normal(0, 8, n)
    systolic = 122 + 12 * hypertension + 2 * a + rng.normal(0, 11, n)
    spo2 = 97 - 2.2 * copd - 1.5 * (procedure == "pneumonia") + rng.normal(0, 1.1, n)
    baseline = 48 - 5 * (severity - 3) - 1.5 * a - 2 * frailty + rng.normal(0, 6, n)

    comorbid = 0.07 * diabetes + 0.02 * hypertension + 0.10 * copd + 0.14 * heart_failure + 0.09 * ckd
    risk_logit = (
        -3.5 + 0.55 * (severity - 3) + 0.03 * np.maximum(age - 65, 0) + 0.6 * diabetes
        + 0.7 * copd + 0.9 * heart_failure + 0.6 * ckd + 0.6 * smoker
        + 0.6 * (procedure == "cardiac_bypass") + 0.03 * (resting_hr - 74)
        - 0.15 * (spo2 - 97) + 0.35 * frailty
    )  # fmt: skip
    complication = (rng.random(n) < _sigmoid(risk_logit)).astype(int)
    log_days = (
        np.log([PROCEDURES[p] for p in procedure])
        + 0.09 * (severity - 3)
        + 0.004 * (age - 55) + 0.012 * np.maximum(age - 70, 0)
        + 0.008 * np.maximum(bmi - 30, 0) * (1 + diabetes)
        + 0.06 * smoker + comorbid + 0.05 * frailty
        + lifestyle_effect(steps, sleep_hours, sleep_quality, pain)
        + 0.17  # re-centres the average patient's activity benefit
    )  # fmt: skip
    noise = rng.normal(0, NOISE_SD, n)
    days = np.exp(log_days + noise + np.log(COMPLICATION_DELAY) * complication)

    return pd.DataFrame({
        "procedure": procedure, "age": age, "bmi": bmi, "severity": severity,
        "daily_steps": steps.round(-1), "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality, "resting_hr": resting_hr.clip(45, 130).round(),
        "systolic_bp": systolic.clip(85, 200).round(), "spo2": spo2.clip(85, 100).round(),
        "pain": pain, "baseline_index": baseline.clip(10, 75).round(),
        "male": male, "smoker": smoker, "diabetes": diabetes, "hypertension": hypertension,
        "copd": copd, "heart_failure": heart_failure, "ckd": ckd,
        "complication": complication, "recovery_days": days,
        # Hidden from the model; used only by the evaluation.
        "_shape": np.exp(rng.normal(0, SHAPE_SD, n)),
        "_best_days": np.exp(log_days + np.log(COMPLICATION_DELAY) * _sigmoid(risk_logit)),
        "_true_risk": _sigmoid(risk_logit),
    })  # fmt: skip


def simulate_observations(baseline, days, shape, at_days, rng):
    """Noisy recovery-index readings for one patient on the given days."""
    from .twin import recovery_curve

    return (recovery_curve(at_days, baseline, days, shape) + rng.normal(0, OBS_SD, len(at_days))).clip(0, 100)
