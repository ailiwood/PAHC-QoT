# PAHC-QoT: Physics-Anchored Hybrid Committees for QoT Estimation under WDM Configuration Shift

[![DOI](https://zenodo.org/badge/DOI/PENDING.svg)](PENDING)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the frozen experiment code, configuration, predictions, and analysis scripts for the manuscript:

**"Physics-Anchored Hybrid Committees for QoT Estimation under WDM Configuration Shift"**

Submitted to *Journal of Optical Communications and Networking* (JOCN).

## Overview

PAHC (Physics-Anchored Hybrid Committee) combines a low-fidelity physics-informed ridge proxy with residual predictions from TabICLv2, TabDPT, and CatBoost for quality-of-transmission (QoT) estimation in wavelength-division multiplexed (WDM) systems. The framework is evaluated under five explicit configuration-shift tasks using independently measured experimental EVM data.

## Repository Structure

```
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── pyproject.toml
├── environment.yml
├── environment-lock-win64.yml
├── requirements-lock.txt
├── .gitignore
├── configs/freeze_v3_2/        # Frozen experiment configurations
├── splits/                     # Frozen split contract (v3.2)
├── src/pahc_qot/               # Core library code
│   ├── data/                   # Data loading and preprocessing
│   ├── features/               # Feature engineering (I0/I1/I2)
│   ├── physics/                # Physics-informed proxy
│   ├── models/                 # Model wrappers (TabPFN, TabICLv2, TabDPT, CatBoost, Mitra)
│   ├── active_probing/         # Active measurement selection strategies
│   ├── conformal/              # Conformal prediction and risk control
│   └── evaluation/             # Metrics, bootstrap, significance testing
├── scripts/                    # Reproducible experiment scripts
├── results/freeze_v3_2/        # Frozen predictions and tables
├── figures/                    # Figure source data and generation scripts
├── tests/                      # Unit and integration tests
└── docs/                       # Documentation
    ├── REPRODUCIBILITY.md
    ├── DATA.md
    ├── MODEL_ASSETS.md
    └── THIRD_PARTY_LICENSES.md
```

## Quick Start

### Environment Setup

```bash
# Create conda environment
conda env create -f environment.yml
conda activate pahc-qot

# OR using pip
pip install -r requirements-lock.txt
```

### Reproduce Frozen Results

```bash
# Fast path: compute metrics from frozen predictions
python scripts/reproduce_tables.py --from-frozen

# Full path: re-train all models (requires GPU, several hours)
python scripts/reproduce_tables.py --full
```

### Smoke Test

```bash
pytest tests/test_smoke_pipeline.py -v
pytest tests/test_split_integrity.py -v
pytest tests/test_no_target_leakage.py -v
pytest tests/test_canonical_numbers.py -v
```

## Data

The primary dataset is from Santos et al. (2024, JOCN), available at:
https://networkdata.hhi.fraunhofer.de/

See `docs/DATA.md` for download instructions, file manifest, and SHA256 checksums.

The external replication dataset is from Zhai et al. (2024, JOCN):
https://github.com/alibaba/alibaba-cloud-transport-system

## Model Assets

See `docs/MODEL_ASSETS.md` for model versions, checkpoints, licenses, and acquisition methods.

## License

Code: MIT License. See `LICENSE` for details.

Model weights: Each model is subject to its own license. See `docs/THIRD_PARTY_LICENSES.md`.

Data: The HHI dataset is publicly available from Fraunhofer HHI. The Alibaba dataset is publicly available from GitHub. No data files are redistributed in this repository.

## Citation

If you use this code or the PAHC method in your research, please cite:

```bibtex
@article{Xia2026PAHC,
  title = {Physics-Anchored Hybrid Committees for {QoT} Estimation under {WDM} Configuration Shift},
  author = {Xia, J. and Xu, H.},
  journal = {Journal of Optical Communications and Networking},
  year = {2026},
  note = {Under review}
}
```

See `CITATION.cff` for the complete metadata.

## Contact

Corresponding author: xiajzs@sina.com
