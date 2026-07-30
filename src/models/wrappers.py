"""TFM wrappers — common interface for TabPFN/TabICL/TabDPT/Mitra.

All wrappers follow the BaseRegressor contract (fit / predict).
Optional predict_with_uncertainties for those that support it.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from src.models.base import BaseRegressor


class TabICLRegressorWrapper(BaseRegressor):
    name = "F2_TabICLv2"

    def fit(self, X, y, **kwargs):
        from tabicl import TabICLRegressor
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.model_ = TabICLRegressor()
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("TabICL wrapper must be fit before predict")
        X = np.asarray(X, dtype=np.float32)
        return self.model_.predict(X)


class TabDPTRegressorWrapper(BaseRegressor):
    name = "F4_TabDPT"

    def fit(self, X, y, **kwargs):
        from tabdpt import TabDPTRegressor
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.model_ = TabDPTRegressor()
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("TabDPT wrapper must be fit before predict")
        X = np.asarray(X, dtype=np.float32)
        return self.model_.predict(X)


class TabPFNRegressorWrapper(BaseRegressor):
    name = "F1_TabPFNv3"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Default to v3 (only license accepted as of 2026-07-27)
        os.environ.setdefault("TABPFN_MODEL_VERSION", "v3")

    def fit(self, X, y, **kwargs):
        from tabpfn import TabPFNRegressor
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        # CPU mode (no CUDA in this environment as of 2026-07-27)
        self.model_ = TabPFNRegressor(device="cpu", random_state=42)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("TabPFN wrapper must be fit before predict")
        X = np.asarray(X, dtype=np.float32)
        return self.model_.predict(X)


class MitraRegressorWrapper(BaseRegressor):
    name = "F3_Mitra_via_AutoGluon"

    def __init__(self, time_limit_s: int = 120, model_path: str = None):
        super().__init__()
        self.time_limit_s = time_limit_s
        self.model_path = model_path

    def fit(self, X, y, **kwargs):
        import pandas as pd
        from autogluon.tabular import TabularPredictor
        X = np.asarray(X)
        cols = [f"f{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=cols)
        df["target"] = y
        path = self.model_path or os.path.join(
            os.environ.get("TMPDIR", "/tmp"), f"mitra_model_{os.getpid()}"
        )
        self.predictor_ = TabularPredictor(
            label="target", problem_type="regression",
            verbosity=0, path=path,
        )
        self.predictor_.fit(df, hyperparameters={"MITRA": {}}, time_limit=self.time_limit_s)
        self.cols_ = cols
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("Mitra wrapper must be fit before predict")
        import pandas as pd
        X = np.asarray(X)
        df = pd.DataFrame(X, columns=self.cols_)
        return self.predictor_.predict(df).values