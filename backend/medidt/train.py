"""Train, select and evaluate the models. Run with `python -m medidt.train`."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)  # fmt: skip
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .simulate import (
    BINARY,
    FEATURES,
    MODIFIABLE,
    NUMERIC,
    PROCEDURES,
    lifestyle_effect,
    simulate_observations,
    simulate_patients,
)  # fmt: skip
from .twin import update_twin

ARTIFACTS = Path(os.getenv("MEDIDT_ARTIFACTS", Path(__file__).parent.parent / "artifacts"))
SEED = 7
N_PATIENTS = 8000

# Directions the forecast may never contradict: more activity cannot lengthen it, etc.
MONOTONE = {
    "daily_steps": -1, "sleep_quality": -1, "pain": 1, "severity": 1,
    "smoker": 1, "diabetes": 1, "copd": 1, "heart_failure": 1, "ckd": 1,
}  # fmt: skip


def encode(frame):
    """Fixed-order numeric matrix for the tree models."""
    out = frame[FEATURES].copy()
    out["procedure"] = out["procedure"].map({p: i for i, p in enumerate(PROCEDURES)})
    return out.astype(float)


def _linear(model):
    columns = ColumnTransformer([
        ("onehot", OneHotEncoder(categories=[range(len(PROCEDURES))]), ["procedure"]),
        ("scale", StandardScaler(), NUMERIC),
        ("flags", "passthrough", BINARY),
    ])  # fmt: skip
    return make_pipeline(columns, model)


def _regression_scores(true, pred):
    return {
        "mae": round(mean_absolute_error(true, pred), 2),
        "rmse": round(root_mean_squared_error(true, pred), 2),
        "r2": round(r2_score(true, pred), 3),
    }


def _twin_scores(test, prior, prior_sd):
    """How the forecast improves as daily readings arrive."""
    rng = np.random.default_rng(SEED)
    # Only patients still recovering after two weeks, so every row covers the same people.
    index = np.flatnonzero(test["recovery_days"].to_numpy() > 14)
    readings = [
        simulate_observations(r.baseline_index, r.recovery_days, r.Shape, np.arange(1, 15), rng)
        for r in test.iloc[index].rename(columns={"_shape": "Shape"}).itertuples()
    ]
    rows = []
    for seen in (0, 3, 7, 14):
        errors, covered = [], []
        for i, values in zip(index, readings, strict=True):
            row = test.iloc[i]
            post = update_twin(
                prior[i], prior_sd, row.baseline_index,
                list(zip(range(1, seen + 1), values[:seen], strict=True)),
            )  # fmt: skip
            errors.append(abs(post.quantile(0.5) - row.recovery_days))
            covered.append(post.quantile(0.1) <= row.recovery_days <= post.quantile(0.9))
        rows.append({
            "days_observed": seen, "mae": round(float(np.mean(errors)), 2),
            "coverage_80": round(float(np.mean(covered)), 3), "patients": len(index),
        })  # fmt: skip
    return rows


def _what_if_scores(test, model):
    """Predicted change in recovery time against the simulator's true change."""
    results = []
    for label, change in {
        "2,000 more steps a day": {"daily_steps": 2000},
        "1 more hour of sleep": {"sleep_hours": 1},
        "Pain lower by 2 points": {"pain": -2},
    }.items():
        # Leave out patients for whom the change would leave the recorded range.
        rows = test[test["pain"] >= 2] if "pain" in change else test
        rows = rows[rows["sleep_hours"] <= 6.5] if "sleep_hours" in change else rows
        after = rows.copy()
        for name, delta in change.items():
            after[name] = after[name] + delta
        predicted = np.exp(model.predict(encode(after)) - model.predict(encode(rows))) - 1
        true = (
            np.exp(
                lifestyle_effect(*(after[c] for c in MODIFIABLE))
                - lifestyle_effect(*(rows[c] for c in MODIFIABLE))
            )
            - 1
        )
        results.append({
            "change": label, "patients": len(rows),
            "predicted_pct": round(100 * float(np.mean(predicted)), 1),
            "true_pct": round(100 * float(np.mean(true)), 1),
        })  # fmt: skip
    return results


def train(n=N_PATIENTS, seed=SEED, out=ARTIFACTS):
    data = simulate_patients(n, seed)
    a, b = int(n * 0.6), int(n * 0.8)
    train_, val, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    X, Xv, Xt = encode(train_), encode(val), encode(test)
    y, yv = np.log(train_["recovery_days"]), np.log(val["recovery_days"])

    monotone = [MONOTONE.get(f, 0) for f in FEATURES]
    common = {"learning_rate": 0.04, "num_leaves": 12, "min_child_samples": 40,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
              "random_state": seed, "deterministic": True, "force_row_wise": True,
              "n_jobs": 1, "verbose": -1}  # fmt: skip
    regressors = {
        "Ridge regression": _linear(Ridge(1.0)),
        "Random forest": RandomForestRegressor(300, min_samples_leaf=4, random_state=seed, n_jobs=-1),
        "LightGBM": LGBMRegressor(
            n_estimators=350, monotone_constraints=monotone,
            monotone_constraints_method="advanced", **common,
        ),
    }  # fmt: skip
    comparison = []
    for name, model in regressors.items():
        model.fit(X, y)
        comparison.append({
            "model": name,
            "validation_mae": round(mean_absolute_error(np.exp(yv), np.exp(model.predict(Xv))), 2),
            "test": _regression_scores(test["recovery_days"], np.exp(model.predict(Xt))),
        })  # fmt: skip
    # The app needs per-feature contributions and direction guarantees, so LightGBM is
    # fixed by design. The comparison above shows what that choice costs or gains.
    forecaster = regressors["LightGBM"]
    residual_sd = float(np.std(yv - forecaster.predict(Xv)))
    prior = np.exp(forecaster.predict(Xt))

    classifiers = {
        "Logistic regression": _linear(LogisticRegression(max_iter=2000)),
        "LightGBM": LGBMClassifier(n_estimators=120, **common),
    }
    losses = {}
    for name, model in classifiers.items():
        model.fit(X, train_["complication"])
        losses[name] = log_loss(val["complication"], model.predict_proba(Xv)[:, 1])
    best = min(losses, key=losses.get)
    risk_model = classifiers[best]
    pv, pt = risk_model.predict_proba(Xv)[:, 1], risk_model.predict_proba(Xt)[:, 1]
    grid = np.linspace(0.05, 0.6, 56)
    threshold = float(grid[np.argmax([f1_score(val["complication"], pv >= g) for g in grid])])
    flagged, actual = pt >= threshold, test["complication"]

    by_procedure = data.iloc[:a].groupby("procedure")["recovery_days"].mean()
    metrics = {
        "data": {
            "source": "synthetic", "patients": n, "seed": seed,
            "train": len(train_), "validation": len(val), "test": len(test),
        },
        "recovery": {
            **_regression_scores(test["recovery_days"], prior),
            "baseline_procedure_average": _regression_scores(
                test["recovery_days"], test["procedure"].map(by_procedure)
            ),
            "best_possible": _regression_scores(test["recovery_days"], test["_best_days"]),
            "comparison": comparison,
        },
        "risk": {
            "model": best, "threshold": round(threshold, 2),
            "complication_rate": round(float(actual.mean()), 3),
            "roc_auc": round(roc_auc_score(actual, pt), 3),
            "best_possible_roc_auc": round(roc_auc_score(actual, test["_true_risk"]), 3),
            "brier": round(brier_score_loss(actual, pt), 3),
            "accuracy": round(accuracy_score(actual, flagged), 3),
            "always_no_accuracy": round(1 - float(actual.mean()), 3),
            "precision": round(precision_score(actual, flagged), 3),
            "recall": round(recall_score(actual, flagged), 3),
            "f1": round(f1_score(actual, flagged), 3),
        },
        "twin": _twin_scores(test, prior, residual_sd),
        "what_if": _what_if_scores(test, forecaster),
        "paper": {"mae": 2.3, "rmse": 3.8, "r2": 0.91, "risk_accuracy": 0.897, "risk_f1": 0.88},
    }  # fmt: skip
    ranges = {f: [float(train_[f].quantile(0.01)), float(train_[f].quantile(0.99))] for f in NUMERIC}
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"forecaster": forecaster, "risk": risk_model, "log_sd": residual_sd, "ranges": ranges},
        out / "models.joblib",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
