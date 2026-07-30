"""MAPIE-based conformal prediction wrapper."""
from __future__ import annotations
import numpy as np
import pandas as pd


def mapie_split_conformal(
    estimator,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_query: pd.DataFrame,
    alpha: float = 0.1,
    method: str = "base",
):
    """Use mapie to compute split-conformal intervals.

    Returns dict with mean prediction, lower, upper, width.
    """
    try:
        from mapie.regression import MapieRegressor
    except ImportError:
        raise ImportError("mapie required; install via `pip install mapie`")
    mapie_est = MapieRegressor(estimator, method=method, cv="prefit")
    mapie_est.fit(X_cal, y_cal)
    y_pred, y_pis = mapie_est.predict(X_query, alpha=alpha)
    lower = y_pis[:, 0, 0]
    upper = y_pis[:, 1, 0]
    return {
        "mean": np.asarray(y_pred),
        "lower": lower,
        "upper": upper,
        "width": upper - lower,
    }


def mapie_coverage(y_true, lower, upper):
    """Empirical coverage."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mapie_conditional_coverage(y_true, lower, upper, strata: np.ndarray):
    """Per-stratum coverage."""
    out = {}
    for s in np.unique(strata):
        mask = strata == s
        if mask.sum() < 5:
            continue
        out[str(s)] = float(np.mean((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])))
    return out