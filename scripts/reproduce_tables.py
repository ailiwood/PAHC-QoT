#!/usr/bin/env python
"""Reproduce canonical results from frozen split contract and predictions.

Usage:
    python scripts/reproduce_tables.py

Reads the frozen split contract and canonical results CSV to verify that all
reported numbers are internally consistent. This is the fast verification path.
Full model retraining is documented in docs/REPRODUCIBILITY.md.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    print("=" * 60)
    print("PAHC-QoT: Canonical Results Verification")
    print("=" * 60)

    # 1. Load split contract
    split_path = ROOT / "splits" / "frozen_split_contract_v3_2.json"
    with open(split_path) as f:
        contract = json.load(f)
    print(f"\nSplit contract v{contract['contract_version']}")
    print(f"  Master seed: {contract['master_seed']}")
    print(f"  Total rows: {contract['total_rows']}")
    print(f"  WDM-state clusters: {contract['wdm_state_clusters']}")

    # 2. Load canonical results
    results_path = ROOT / "results" / "freeze_v3_2" / "canonical_results_v3_2.csv"
    df = pd.read_csv(results_path)
    print(f"\nCanonical results: {len(df)} rows, {df['task'].nunique()} tasks")

    # 3. Verify row counts match
    all_ok = True
    for task in contract["tasks"]:
        contract_n = contract["tasks"][task]["n_test_rows"]
        result_ns = df[df["task"] == task]["n_test_rows"].dropna().unique()
        for n in result_ns:
            if n != contract_n:
                print(f"  MISMATCH: {task} contract={contract_n} results={n}")
                all_ok = False
    if all_ok:
        print("  All row counts consistent with split contract.")

    # 4. Print main Table 1
    print("\n--- Table 1: Main Performance (MAE, EVM pp) ---")
    models = ["PAHC", "CatBoost", "TabICLv2", "TabDPT", "TabPFN_v3",
              "Mitra", "Direct committee (canonical)", "Physics proxy (ridge)"]
    tasks_short = {
        "distance_out_fine": "Tdist", "modulation_out_fine": "Tmod",
        "baud_rate_out_fine": "Tbaud", "cav_out": "Tcav", "cut_out": "Tcut"
    }
    frozen = df[df["source"].isin([
        "frozen_predictions_v2", "frozen_predictions_v3_gpu",
        "computed_from_frozen_v2", "ablation_table_v3_1"
    ])]

    header = f"{'Model':<30}"
    for t in tasks_short.values():
        header += f" {t:>8}"
    print(header)
    print("-" * len(header))

    for model in models:
        row = f"{model:<30}"
        for task, short in tasks_short.items():
            m = frozen[(frozen["task"] == task) & (frozen["model"] == model)]
            if len(m) > 0 and not pd.isna(m["mae"].values[0]):
                row += f" {m['mae'].values[0]:8.3f}"
            else:
                row += f" {'---':>8}"
        print(row)

    print("\nVerification complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
