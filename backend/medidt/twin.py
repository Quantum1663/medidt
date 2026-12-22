"""The digital twin: a recovery curve that is corrected by each new measurement.

The machine-learning model gives a starting belief about how long recovery will
take. Every recorded recovery-index reading then updates that belief with Bayes'
rule. With no readings the twin equals the model. With many, the patient's own
data dominates.
"""

from dataclasses import dataclass

import numpy as np

from .simulate import OBS_SD, RECOVERED_INDEX, SHAPE_SD

MAX_DAYS = 365


def recovery_curve(t, baseline, days, shape=1.0):
    """Index on day t. Starts at `baseline`, passes 90 on day `days`, levels off at 100."""
    t = np.maximum(np.asarray(t, dtype=float), 0)
    rate = np.log((100 - baseline) / (100 - RECOVERED_INDEX))
    return 100 - (100 - baseline) * np.exp(-rate * (t / days) ** shape)


@dataclass
class Posterior:
    """Weighted grid over (days to recovery, curve shape)."""

    baseline: float
    days: np.ndarray  # shape (n,)
    shapes: np.ndarray  # shape (m,)
    weights: np.ndarray  # shape (n, m), sums to 1

    def quantile(self, q):
        cdf = np.cumsum(self.weights.sum(axis=1))
        return float(np.exp(np.interp(q, cdf, np.log(self.days))))

    def band(self, t, qs=(0.1, 0.5, 0.9), today=0.0, speed=1.0):
        """Quantiles of the index on each day in `t`.

        `speed` multiplies the pace of recovery after `today`. A scenario that cuts
        the remaining time to 80% therefore uses speed 1/0.8. The past never changes.
        """
        t = np.asarray(t, dtype=float)
        warped = np.where(t <= today, t, today + (t - today) * speed)
        curves = recovery_curve(
            warped[:, None, None], self.baseline, self.days[None, :, None], self.shapes[None, None, :]
        ).reshape(len(t), -1)
        w = self.weights.ravel()
        keep = w > 1e-7
        curves, w = curves[:, keep], w[keep] / w[keep].sum()
        order = np.argsort(curves, axis=1)
        cdf = np.cumsum(w[order], axis=1)
        ranked = np.take_along_axis(curves, order, axis=1)
        return np.array([[np.interp(q, c, r) for q in qs] for c, r in zip(cdf, ranked, strict=True)])


def update_twin(prior_days, prior_log_sd, baseline, observations=()) -> Posterior:
    """Combine the model's forecast with `observations`, a list of (day, index) pairs."""
    baseline = float(np.clip(baseline, 0, RECOVERED_INDEX - 5))
    z = np.linspace(-5, 5, 241)
    days = np.clip(prior_days * np.exp(z * prior_log_sd), 1, None)
    s = np.linspace(-3, 3, 25)
    shapes = np.exp(s * SHAPE_SD)
    log_w = -0.5 * z[:, None] ** 2 - 0.5 * s[None, :] ** 2
    for day, index in observations:
        expected = recovery_curve(day, baseline, days[:, None], shapes[None, :])
        log_w = log_w - 0.5 * ((index - expected) / OBS_SD) ** 2
    w = np.exp(log_w - log_w.max())
    return Posterior(baseline, days, shapes, w / w.sum())
