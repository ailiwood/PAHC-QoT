# Reproducibility Guide

## Environment

The experiments were conducted on:
- **OS**: Windows 11 Pro (build 22631)
- **CPU**: AMD Ryzen 9 9950X 16-Core
- **RAM**: 64 GB
- **GPU**: NVIDIA GeForce RTX 5070 Ti (16 GB VRAM)
- **CUDA**: 12.8
- **Python**: 3.11.15

Exact package versions are recorded in `requirements-lock.txt` and `environment-lock-win64.yml`.

## Model Versions

| Model | Package | Version | Notes |
|-------|---------|---------|-------|
| CatBoost | catboost | 1.2.10 | GPU training |
| TabICLv2 | tabicl | 2.1.1 | In-context learning |
| TabDPT | tabdpt | 1.2.0 | CPU-only (Windows lacks Triton) |
| TabPFN v3 | tabpfn | 8.1.0 | Requires Prior Labs API key |
| Mitra | autogluon | 1.5.0 | Via autogluon.tabular.models.mitra |
| Physics proxy | scikit-learn | 1.7.2 | Ridge regression (alpha=1.0) |

## Data

### Primary Dataset (HHI Experimental WDM)

Santos et al. (2024) "Experimental Dataset for Developing and Testing ML Models in Optical Communication Systems", JOCN, DOI: 10.1364/JOCN.531788

Download from: https://networkdata.hhi.fraunhofer.de/

File: `experimental_dataset_01.zip` (35.0 GB)
SHA256: `6c71195cd2a67953897429af239f2ff46f5051b278e231c4409c050900366da5`

After extraction: 23 files, 12,672 rows × 66 columns

### External Dataset (Alibaba Production Network)

Zhai et al. (2024) "Open-Source Data for QoT Estimation in Optical Networks from Alibaba", JOCN, DOI: 10.1364/JOCN.504549

Download from: https://github.com/alibaba/alibaba-cloud-transport-system

10,322 pre-FEC BER records, 4 OCH groups

## Reproduction Commands

### Quick verification (uses frozen predictions):

```bash
python scripts/reproduce_tables.py --from-frozen
python scripts/reproduce_figures.py --from-frozen
pytest tests/test_canonical_numbers.py -v
```

### Full reproduction (re-trains all models):

```bash
python scripts/reproduce_tables.py --full --seed 20260728
```

Note: Full reproduction requires:
- TabPFN v3 license key (https://ux.priorlabs.ai)
- NVIDIA GPU with ≥12 GB VRAM for TabICLv2 and CatBoost
- Several hours for complete training + prediction

## Frozen Split Contract

The exact train/dev/calibration/test partitions are defined in `splits/frozen_split_contract_v3_2.json`.

Master seed: 20260728

## Known Limitations

1. TabDPT uses CPU inference on Windows due to missing Triton/flash-attention kernels
2. Mitra failed on CAV-out and CUT-out tasks (AutoGluon row-limit constraint)
3. TabPFN v3 requires a Prior Labs API key for activation
4. Full GPU training was tested only on RTX 5070 Ti (16 GB); other GPUs may require batch size adjustments
