"""Leakage-free preprocessor — scaler/imputer/encoder fit on train only.

Per R10 红线: preprocessor must be fit on training fold only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


class LeakageFreePreprocessor:
    """Preprocess numeric features without leakage across train/cal/test splits.

    Usage:
        pp = LeakageFreePreprocessor()
        pp.fit(X_train_df)         # fit only on train
        X_train_proc = pp.transform(X_train_df)
        X_cal_proc = pp.transform(X_cal_df)   # no fit
        X_test_proc = pp.transform(X_test_df)  # no fit
    """

    def __init__(self, imputer_strategy: str = "median", scaler_with_mean: bool = True):
        self.imputer_strategy = imputer_strategy
        self.scaler_with_mean = scaler_with_mean

    def fit(self, X: pd.DataFrame) -> "LeakageFreePreprocessor":
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.feature_names_ = num_cols
        self.imputer_ = SimpleImputer(strategy=self.imputer_strategy).fit(X[num_cols].values)
        X_imp = self.imputer_.transform(X[num_cols].values)
        self.scaler_ = StandardScaler(with_mean=self.scaler_with_mean).fit(X_imp)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("LeakageFreePreprocessor must be fit before transform")
        return self.scaler_.transform(self.imputer_.transform(X[self.feature_names_].values))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        self.fit(X)
        return self.transform(X)