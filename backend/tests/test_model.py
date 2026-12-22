import numpy as np
import pytest

from medidt.predictor import model_metrics, models
from medidt.simulate import FEATURES, simulate_patients
from medidt.train import encode
from medidt.twin import recovery_curve, update_twin


def test_simulator_is_reproducible():
    assert simulate_patients(50, 1).equals(simulate_patients(50, 1))


def test_curve_meets_its_definition():
    assert recovery_curve(0, 40, 30) == pytest.approx(40)
    for shape in (0.8, 1, 1.3):
        assert recovery_curve(30, 40, 30, shape) == pytest.approx(90)


def test_hidden_columns_never_reach_the_model():
    assert not {"complication", "recovery_days", "_shape", "_best_days", "_true_risk"} & set(FEATURES)


def test_model_beats_baseline_and_not_the_ceiling():
    m = model_metrics()["recovery"]
    assert m["mae"] < 0.75 * m["baseline_procedure_average"]["mae"]
    assert m["mae"] >= m["best_possible"]["mae"]  # beating it would mean a data leak


def test_forecast_never_gets_longer_with_more_steps():
    rows = simulate_patients(200, 99)
    previous = None
    for steps in range(0, 15000, 1000):
        now = models()["forecaster"].predict(encode(rows.assign(daily_steps=steps)))
        if previous is not None:
            assert (now <= previous + 1e-9).all()
        previous = now


def test_twin_without_readings_is_the_model_forecast():
    assert update_twin(40, 0.17, 45).quantile(0.5) == pytest.approx(40, rel=0.02)


@pytest.mark.parametrize("true_days", [28, 58])
def test_readings_pull_the_twin_towards_the_truth_and_narrow_it(true_days):
    readings = [(d, float(recovery_curve(d, 45, true_days))) for d in range(1, 22)]
    before, after = update_twin(40, 0.17, 45), update_twin(40, 0.17, 45, readings)
    assert abs(after.quantile(0.5) - true_days) < abs(before.quantile(0.5) - true_days) / 2
    width = lambda p: np.log(p.quantile(0.9) / p.quantile(0.1))  # noqa: E731
    assert width(after) < width(before)


def test_scenario_changes_the_future_only():
    twin = update_twin(40, 0.17, 45)
    days = np.arange(0, 40)
    base, faster = twin.band(days, today=10)[:, 1], twin.band(days, today=10, speed=1.3)[:, 1]
    assert np.allclose(base[:11], faster[:11])
    assert (faster[11:] > base[11:]).all()


def test_intervals_are_calibrated():
    for row in model_metrics()["twin"]:
        assert 0.74 <= row["coverage_80"] <= 0.88


def test_more_readings_mean_smaller_errors():
    maes = [row["mae"] for row in model_metrics()["twin"]]
    assert maes == sorted(maes, reverse=True)
