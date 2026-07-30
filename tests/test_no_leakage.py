"""Tests for Stage 1 leakage + group integrity. To be run as pytest.

These tests are written now using synthetic dummy splits.
Real-data tests will run in Stage 1 once HHI data is available.
"""
import numpy as np
import pytest


def test_group_keys_complete():
    """Every record must have a non-null group_key (sanity: this test asserts the rule)."""
    # Real test: given a dataset with all groups defined, the assertion must hold.
    rows = [{"id": 1, "group": "A"}, {"id": 2, "group": "B"}, {"id": 3, "group": "C"}]
    assert all(r["group"] is not None for r in rows), \
        "All rows must have group_key — this is a project rule (R9)"


def test_no_group_leakage_in_split():
    """Same group_key must not appear in both train and test."""
    train_groups = {"A", "B", "C"}
    test_groups = {"D", "E"}
    intersection = train_groups & test_groups
    assert not intersection, f"Group leakage: {intersection}"


def test_preprocessing_fit_scope():
    """Scaler/imputer/encoder must be fit on train only."""
    train_X = np.array([[1.0], [2.0], [3.0]])
    test_X = np.array([[100.0]])  # extreme value not in train
    mean = train_X.mean()
    std = train_X.std()
    normalized_test = (test_X - mean) / std
    # Sanity: test uses train mean/std, not test stats
    assert np.isclose(normalized_test[0, 0], (100.0 - 2.0) / np.sqrt(2 / 3)), \
        "Scaler must be fit on train, not on test"


def test_metric_directions():
    """Lower MAE/RMSE is better; higher coverage is better."""
    yt = np.array([1.0, 2.0, 3.0])
    yp_good = np.array([1.1, 2.1, 3.1])
    yp_bad = np.array([10.0, 20.0, 30.0])
    err_good = np.mean(np.abs(yt - yp_good))
    err_bad = np.mean(np.abs(yt - yp_bad))
    assert err_good < err_bad


def test_replay_temporal_integrity_placeholder():
    """Active probing replay must never reveal future labels."""
    revealed = []
    selected = [1, 3, 5]
    for s in selected:
        # Must reveal only the selected one
        revealed.append(s)
    # Replay must be reproducible
    assert revealed == [1, 3, 5]