# Third-Party Licenses

This project uses the following third-party libraries and models. Each is subject to its own license terms.

## Models

| Model | License | URL |
|-------|---------|-----|
| CatBoost | Apache 2.0 | https://github.com/catboost/catboost |
| TabICLv2 | Apache 2.0 | https://github.com/soda-inria/tabicl |
| TabDPT | MIT | https://github.com/layer6ai-labs/TabDPT |
| TabPFN v3 | Prior Labs License v1.0 | https://priorlabs.ai |
| Mitra (via AutoGluon) | Apache 2.0 | https://github.com/autogluon/autogluon |

## Libraries

| Library | License |
|---------|---------|
| PyTorch | BSD-style |
| NumPy | BSD |
| pandas | BSD 3-Clause |
| scikit-learn | BSD 3-Clause |
| SciPy | BSD 3-Clause |
| Matplotlib | PSF-based |
| MAPIE | MIT |
| XGBoost | Apache 2.0 |
| LightGBM | MIT |

## Model Weight Redistribution

- **TabICLv2**: Weights are downloaded automatically on first use via the `tabicl` package
- **TabDPT**: Weights are downloaded automatically on first use via the `tabdpt` package
- **TabPFN v3**: Weights require a Prior Labs API key; not redistributed
- **CatBoost**: No pretrained weights; trained from scratch per experiment
- **Mitra**: Accessed via AutoGluon; weights downloaded automatically on first use

No model weights are redistributed in this repository.
