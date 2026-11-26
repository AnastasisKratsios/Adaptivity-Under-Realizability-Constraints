"""Independent numerical definitions used to audit the recorded summaries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def first_crossing(levels: Sequence[float], errors: Sequence[float], threshold: float) -> dict[str, Any]:
    """Equation (18), for a finite piecewise-linear curve beginning at zero.

    Returns no point when the clean error is above threshold. A right-censored
    point means every supplied level meets the threshold; no extrapolation is
    made. Running time and extra storage are linear in the number of levels.
    """
    x, y = np.asarray(levels, dtype=np.float64), np.asarray(errors, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or x.size < 2:
        raise ValueError("levels and errors must be equal-length vectors with at least two samples.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(threshold):
        raise ValueError("Noise levels, errors, and threshold must be finite.")
    if x[0] != 0 or np.any(np.diff(x) <= 0) or np.any(y < 0) or threshold < 0:
        raise ValueError("Levels must increase strictly from zero; errors and threshold must be nonnegative.")
    if y[0] > threshold:
        return {"status": "not_reached_at_zero", "noise": None, "lower": None, "upper": None}
    for i in range(1, len(x)):
        if y[i] > threshold:
            low, high = float(x[i - 1]), float(x[i])
            a, b = float(y[i - 1]), float(y[i])
            # The previous samples satisfy the threshold, hence b-a is positive.
            fraction = (threshold - a) / (b - a)
            return {
                "status": "bracketed",
                "noise": low + fraction * (high - low),
                "lower": low,
                "upper": high,
                "lower_error": a,
                "upper_error": b,
            }
    return {"status": "right_censored", "noise": float(x[-1]), "lower": float(x[-1]), "upper": None}


def seed_statistics(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation of exactly three finite seed means."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("Expected exactly three finite seed means.")
    return float(array.mean()), float(array.std(ddof=1))


def selected_noise(row: dict[str, Any]) -> bool:
    """The 198 model/noise conditions used in Figure 6 and Table 4."""
    eta = row["test_noise"]
    return (
        row["family"] == "value"
        and eta in (0.02, 0.08)
        and (
            (
                row["method"] == "guided"
                and row["pretrain_noise"] in (0.0, eta)
                and row["joint_noise"] in (0.0, eta)
            )
            or (
                row["method"] in ("grid", "adaptive")
                and row["budget"] == 14
                and eta == 0.08
                and row["joint_noise"] == 0.08
            )
        )
    )
