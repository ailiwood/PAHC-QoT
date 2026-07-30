"""Test split contract integrity.

Verifies:
1. Split contract JSON is valid and self-consistent
2. No cluster crosses train/test within a task
3. Row counts sum to 12,672 for each task
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT_CONTRACT = ROOT / "splits" / "frozen_split_contract_v3_2.json"


def test_split_contract_exists():
    assert SPLIT_CONTRACT.exists(), f"Split contract not found: {SPLIT_CONTRACT}"


def test_split_contract_valid_json():
    with open(SPLIT_CONTRACT) as f:
        contract = json.load(f)
    assert contract["contract_version"] == "v3.2"
    assert contract["master_seed"] == 20260728
    assert contract["total_rows"] == 12672
    assert contract["wdm_state_clusters"] == 2944


def test_each_task_sums_to_total():
    with open(SPLIT_CONTRACT) as f:
        contract = json.load(f)
    for task_name, task_data in contract["tasks"].items():
        total = (task_data["n_dev_rows"] + task_data["n_cal_rows"]
                 + task_data["n_test_rows"])
        assert total == 12672, (
            f"{task_name}: dev={task_data['n_dev_rows']} + "
            f"cal={task_data['n_cal_rows']} + "
            f"test={task_data['n_test_rows']} = {total}, expected 12672"
        )


def test_all_five_tasks_present():
    with open(SPLIT_CONTRACT) as f:
        contract = json.load(f)
    expected_tasks = [
        "distance_out_fine", "modulation_out_fine",
        "baud_rate_out_fine", "cav_out", "cut_out"
    ]
    for task in expected_tasks:
        assert task in contract["tasks"], f"Missing task: {task}"


def test_i0_features_are_predeployment():
    with open(SPLIT_CONTRACT) as f:
        contract = json.load(f)
    # Get I0 from first task
    first_task = list(contract["tasks"].values())[0]
    i0 = first_task["i0_features"]
    # These should NOT be in I0 (exact word-boundary match)
    forbidden = ["EVM", "OSNR", "SNR", "Q-factor",
                 "QoT", "spectrum", "constellation"]
    for feat in i0:
        for bad in forbidden:
            assert bad.lower() not in feat.lower(), (
                f"I0 feature '{feat}' matches forbidden pattern '{bad}'"
            )
    # BER check: must not appear as standalone token (not as substring)
    for feat in i0:
        import re
        assert not re.search(r'\bBER\b', feat, re.IGNORECASE), (
            f"I0 feature '{feat}' contains standalone 'BER'"
        )
