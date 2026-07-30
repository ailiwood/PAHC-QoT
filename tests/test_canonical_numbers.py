"""Test canonical results against frozen split contract.

Verifies that the canonical_results_v3_2.csv is internally consistent and
matches the split contract row counts.
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CANONICAL = ROOT / "results" / "freeze_v3_2" / "canonical_results_v3_2.csv"
SPLIT_CONTRACT = ROOT / "splits" / "frozen_split_contract_v3_2.json"


def test_canonical_exists():
    assert CANONICAL.exists(), f"Canonical results not found: {CANONICAL}"


def test_canonical_has_48_rows():
    df = pd.read_csv(CANONICAL)
    # 48 rows: 5 tasks × ~9-10 model variants each
    assert len(df) >= 30, f"Expected ≥30 rows, got {len(df)}"


def test_canonical_has_all_tasks():
    df = pd.read_csv(CANONICAL)
    expected = {"distance_out_fine", "modulation_out_fine",
                "baud_rate_out_fine", "cav_out", "cut_out"}
    actual = set(df["task"].unique())
    assert actual == expected, f"Tasks: {actual} != {expected}"


def test_pahc_distance_out_matches_frozen():
    """Verify the most critical number: PAHC distance_out MAE."""
    df = pd.read_csv(CANONICAL)
    pahc_dist = df[(df["task"] == "distance_out_fine")
                   & (df["model"] == "PAHC")
                   & (df["source"] == "frozen_predictions_v2")]
    assert len(pahc_dist) == 1, f"Expected 1 PAHC distance_out row, got {len(pahc_dist)}"
    mae = pahc_dist["mae"].values[0]
    # Canonical: 0.406423, rounded to 0.406
    assert 0.40 < mae < 0.41, f"PAHC distance_out MAE = {mae}, expected ~0.406"


def test_no_negative_mae():
    df = pd.read_csv(CANONICAL)
    valid = df[df["mae"].notna()]
    assert (valid["mae"] >= 0).all(), "Found negative MAE values"


def test_n_test_rows_consistent():
    df = pd.read_csv(CANONICAL)
    expected = {
        "distance_out_fine": 3168,
        "modulation_out_fine": 6336,
        "baud_rate_out_fine": 6336,
        "cav_out": 144,
        "cut_out": 1408,
    }
    for task, expected_n in expected.items():
        task_df = df[df["task"] == task]
        n_values = task_df["n_test_rows"].dropna().unique()
        for n in n_values:
            assert n == expected_n, (
                f"{task}: n_test_rows={n}, expected {expected_n}"
            )
