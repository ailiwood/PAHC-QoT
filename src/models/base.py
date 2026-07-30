"""Base interfaces for models — sklearn-like fit/predict contract."""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from typing import Optional


class BaseRegressor(ABC):
    """All regressors must implement fit/predict. predict_with_uncertainties is optional."""

    name: str = "BaseRegressor"

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.is_fitted_ = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **fit_kwargs) -> "BaseRegressor":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def predict_with_uncertainties(
        self, X: np.ndarray, quantiles: Optional[list[float]] = None
    ) -> dict:
        """Return {'mean':..., 'std':..., 'quantiles':{q:...}} if supported; else raise NotImplementedError."""
        raise NotImplementedError(f"{self.name} does not support uncertainty quantification")


class IdentityRegressor(BaseRegressor):
    """B0 baseline: predict the global mean of y seen in fit."""

    name = "B0_global_mean"

    def fit(self, X: np.ndarray, y: np.ndarray, **fit_kwargs):
        self.mean_ = float(np.mean(y))
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("IdentityRegressor must be fit before predict")
        return np.full(X.shape[0], self.mean_, dtype=np.float64)


class MedianRegressor(BaseRegressor):
    """B0 baseline: predict the global median of y seen in fit."""

    name = "B0_global_median"

    def fit(self, X: np.ndarray, y: np.ndarray, **fit_kwargs):
        self.median_ = float(np.median(y))
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("MedianRegressor must be fit before predict")
        return np.full(X.shape[0], self.median_, dtype=np.float64)