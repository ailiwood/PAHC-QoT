"""Conformal prediction + risk control for QoT decision making.

Uses mapie for split conformal; CV+ if available.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def split_conformal_interval(
    y_cal: np.ndarray, y_pred_cal: np.ndarray, alpha: float = 0.1
) -> float:
    """Compute nonconformity quantile from calibration set.

    Returns the half-width such that P(Y ∈ [y_pred - width, y_pred + width]) ≥ 1 - alpha
    over the calibration distribution.
    """
    residuals = np.abs(y_cal - y_pred_cal)
    n = len(residuals)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return float(np.quantile(residuals, q_level))


def predict_with_intervals(y_pred, half_width: float) -> dict:
    y_pred = np.asarray(y_pred)
    width_arr = np.full_like(y_pred, 2 * half_width, dtype=np.float64)
    return {
        "mean": y_pred,
        "lower": y_pred - half_width,
        "upper": y_pred + half_width,
        "width": width_arr,
    }


def decide_action(
    pred_lower: np.ndarray,
    pred_upper: np.ndarray,
    safety_threshold: float,
    escalation_threshold: float = None,
) -> np.ndarray:
    """Decision logic for QoT service provisioning.

    safety_threshold: QoT minimum acceptable level (e.g., minimum required GSNR)
    escalation_threshold: if set, predictions below this trigger Escalate

    Returns array of 'Accept' / 'Measure more' / 'Escalate' strings.
    """
    if escalation_threshold is None:
        escalation_threshold = safety_threshold * 0.85
    actions = np.full(len(pred_lower), "Measure more", dtype=object)
    # Accept: lower bound meets safety threshold
    accept_mask = pred_lower >= safety_threshold
    # Escalate: upper bound below safety threshold (no hope)
    escalate_mask = pred_upper < safety_threshold
    # Severe: even upper bound below escalation_threshold
    severe_mask = pred_upper < escalation_threshold
    actions[accept_mask] = "Accept"
    actions[severe_mask] = "Escalate"
    return actions


def compute_metrics(y_true, actions, safety_threshold):
    """Compute FAR (false accept), unnecessary escalation rate, automation coverage."""
    n = len(y_true)
    accepted = actions == "Accept"
    escalated = actions == "Escalate"
    # False accept: accepted but actually fails safety threshold
    far = float(np.sum(accepted & (y_true < safety_threshold)) / max(np.sum(accepted), 1))
    # Unnecessary escalation: escalated but actually passes
    unc_esc = float(np.sum(escalated & (y_true >= safety_threshold)) / max(np.sum(escalated), 1))
    # Automation coverage: fraction that is auto-decided (Accept or Escalate)
    auto = accepted | escalated
    auto_cov = float(np.sum(auto) / n)
    return {
        "false_accept_rate": far,
        "unnecessary_escalation_rate": unc_esc,
        "automation_coverage": auto_cov,
        "n_accepted": int(np.sum(accepted)),
        "n_escalated": int(np.sum(escalated)),
        "n_measure_more": int(n - np.sum(auto)),
        "n_total": n,
    }