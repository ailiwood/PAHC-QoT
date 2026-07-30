# Frozen Split Contract v3.2 — README

> Frozen: 2026-07-28
> Master seed: 20260728
> Contract version: v3.2 (FINAL)

## Summary

This split contract defines the train/dev/calibration/test partitions for the five configuration-shift QoT estimation tasks evaluated in the PAHC manuscript.

## Data Hierarchy

```
12,672 measurement rows (EVM readings)
  └── 2,944 WDM-state clusters = unique (basic_condition, CAV) combinations
      └── 16 basic conditions = 2 SR × 2 Mod × 4 Dist
          └── 184 distinct 80-bit binary WDM occupancy vectors (CAVs)
              └── 9 CUT positions: [1, 11, 21, 31, 41, 51, 61, 71, 80]
```

## Task Definitions

| Task | Held-Out | Train Conditions | Test Condition | Test Rows | Test Clusters |
|------|----------|-----------------|----------------|-----------|---------------|
| `distance_out_fine` | Distance | D ∈ {0, 80, 160} km | D = 240 km | 3,168 | 736 |
| `modulation_out_fine` | Modulation | QPSK (M=4) | 16-QAM (M=16) | 6,336 | 1,472 |
| `baud_rate_out_fine` | Baud rate | SR = 28 GBd | SR = 32 GBd | 6,336 | 1,472 |
| `cav_out` | CAV | 183 CAVs | 1 frozen held-out CAV | 144 | 144 |
| `cut_out` | CUT position | 8 CUT positions | 1 frozen held-out CUT | 1,408 | 1,408 |

## Split Protocol

1. The target condition level is entirely sequestered as the outer test set
2. Source-condition clusters are divided 80/20 into development and calibration partitions
3. All feature transformations, model selection, and hyperparameter choices are restricted to development data
4. The calibration partition is used ONLY for conformal prediction diagnostics
5. The outer test condition is evaluated ONCE after all development choices are frozen
6. Master seed 20260728 governs all random operations

## Input Feature Boundary (I0 only)

The 14 I0 features used in all experiments:
- Symbol Rate (GB)
- Modulation Order
- Number of Channels
- WDM Grid Start (THz)
- WDM Grid End (THz)
- Channel Spacing (GHz)
- CUT (THz)
- CUT #
- Distance(km)
- Channel Launch Power Span 1 (dBm)
- Channel Launch Power Span 2 (dBm)
- Channel Launch Power Span 3 (dBm)
- CAV_len (number of occupied channels)
- CAV_ones (number of '1' bits in occupancy vector)

Post-deployment telemetry, received spectra, OSNR-like quantities, constellation-derived variables, and EVM are EXCLUDED from I0.

## Target Label

EVM (%) — independently measured, continuous. Audited for independence from the input-generation process.

## Files

- `frozen_split_contract_v3_2.json` — Full contract with per-task row IDs
- `frozen_split_contract_v3_2.csv` — Tabular summary
- `sha256.txt` — SHA256 of JSON contract
