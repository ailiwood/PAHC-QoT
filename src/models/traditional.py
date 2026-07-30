"""Traditional ML baselines (B2: CatBoost, ExtraTrees, XGBoost, LightGBM; B3: GPR)."""
from __future__ import annotations
import numpy as np
from src.models.base import BaseRegressor


class CatBoostRegressorWrapper(BaseRegressor):
    name = "B2_CatBoost"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        default = dict(iterations=200, depth=6, learning_rate=0.05, verbose=0, random_seed=42)
        default.update(self.kwargs)
        self.params = default

    def fit(self, X, y, **fit_kwargs):
        from catboost import CatBoostRegressor
        self.model_ = CatBoostRegressor(**self.params)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return self.model_.predict(X)


class ExtraTreesRegressorWrapper(BaseRegressor):
    name = "B2_ExtraTrees"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        default = dict(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
        default.update(self.kwargs)
        self.params = default

    def fit(self, X, y, **fit_kwargs):
        from sklearn.ensemble import ExtraTreesRegressor
        self.model_ = ExtraTreesRegressor(**self.params)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return self.model_.predict(X)


class XGBoostRegressorWrapper(BaseRegressor):
    name = "B2_XGBoost"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        default = dict(n_estimators=200, max_depth=6, learning_rate=0.05,
                       random_state=42, n_jobs=-1, tree_method="hist")
        default.update(self.kwargs)
        self.params = default

    def fit(self, X, y, **fit_kwargs):
        from xgboost import XGBRegressor
        self.model_ = XGBRegressor(**self.params)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return self.model_.predict(X)


class LightGBMRegressorWrapper(BaseRegressor):
    name = "B2_LightGBM"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        default = dict(n_estimators=200, max_depth=6, learning_rate=0.05,
                       random_state=42, n_jobs=-1, verbose=-1)
        default.update(self.kwargs)
        self.params = default

    def fit(self, X, y, **fit_kwargs):
        from lightgbm import LGBMRegressor
        self.model_ = LGBMRegressor(**self.params)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return self.model_.predict(X)


class GPRRegressorWrapper(BaseRegressor):
    name = "B3_GPR"

    def __init__(self, kernel=None, **kwargs):
        super().__init__(**kwargs)
        self.kernel = kernel

    def fit(self, X, y, **fit_kwargs):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        if self.kernel is None:
            self.kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=0.1)
        self.model_ = GaussianProcessRegressor(kernel=self.kernel, alpha=1e-6, normalize_y=True, random_state=42)
        self.model_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_with_std(self, X):
        yp, std = self.model_.predict(X, return_std=True)
        return {"mean": yp, "std": std}