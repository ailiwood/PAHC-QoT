"""Core regression metrics with per-group aggregation support."""
from __future__ import annotations
import numpy as np
from typing import Sequence


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error (positive = under-predict)."""
    return float(np.mean(y_pred - y_true))


def p95_abs_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.percentile(np.abs(y_true - y_pred), 95))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R^2 — secondary metric only; NEVER as primary innovation evidence."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr
    rho, _ = spearmanr(y_true, y_pred)
    return float(rho) if not np.isnan(rho) else 0.0


def compute_all(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "P95_abs_error": p95_abs_error(y_true, y_pred),
        "R2": r2(y_true, y_pred),
    }


def per_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_keys: Sequence,
) -> dict:
    """Aggregate metrics by configuration group.

    Returns dict: {group_key: {'MAE':..., 'RMSE':..., 'n':...}}
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for g in set(group_keys):
        mask = np.array([k == g for k in group_keys])
        if mask.sum() == 0:
            continue
        out[g] = {**compute_all(y_true[mask], y_pred[mask]), "n": int(mask.sum())}
    return out


def aggregate_group_metrics(per_group: dict) -> dict[str, float]:
    """Aggregate per-group metrics to single number (mean across groups)."""
    if not per_group:
        return {}
    keys = ["MAE", "RMSE", "bias", "P95_abs_error"]
    out = {}
    for k in keys:
        vals = [per_group[g][k] for g in per_group if not np.isnan(per_group[g][k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out