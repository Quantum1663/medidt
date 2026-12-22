"""Invented example patients, so a new account has something to explore."""

import numpy as np

from .db import Observation, Patient
from .simulate import FEATURES, simulate_observations, simulate_patients

# (name, procedure, days of readings, pace relative to the simulator's outcome)
EXAMPLES = [
    ("Asha Demo", "knee_replacement", 16, 1.0),
    ("Ben Demo", "cardiac_bypass", 24, 1.7),
    ("Chitra Demo", "caesarean", 9, 0.7),
    ("Dev Demo", "pneumonia", 6, 1.0),
    ("Esther Demo", "hip_replacement", 0, 1.0),
]


def sample_patients(owner_id):
    pool = simulate_patients(400, seed=2026)
    rng = np.random.default_rng(2026)
    patients = []
    for name, procedure, last_day, pace in EXAMPLES:
        row = pool[(pool["procedure"] == procedure) & (pool["complication"] == 0)].iloc[1]
        days = np.arange(1, last_day + 1, 2 if last_day > 10 else 1)
        values = simulate_observations(
            row["baseline_index"], row["recovery_days"] * pace, row["_shape"], days, rng
        )
        # Convert NumPy values to the plain types that database drivers accept.
        fields = {f: Patient.__table__.c[f].type.python_type(row[f]) for f in FEATURES}
        patients.append(Patient(
            owner_id=owner_id, name=name, **fields,
            observations=[
                Observation(day=int(d), recovery_index=round(float(v), 1))
                for d, v in zip(days, values, strict=True)
            ],
        ))  # fmt: skip
    return patients
