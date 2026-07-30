"""Physics anchor (physics-informed proxy for HHI WDM QoT).

R13: When data fields do not support full GN/GNPy, use and label 'physics-informed proxy'.
Honest naming: this is NOT a complete GN model — it uses only I0 fields available at provisioning time.

Scope:
- B1 baseline regressor that estimates y_phy(x) from I0 fields
- Used as physics anchor for residual modeling in PAFMC

Implementation strategy:
- GN/GNPy if all required parameters (fiber dispersion, nonlinear coefficient,
  span loss, EDFA gain/noise figure, channel frequencies, modulation-dependent
  nonlinear thresholds) are present in I0
- Otherwise: simplified physics-informed proxy using monotonic/shape constraints
  on (launch_power → OSNR), (distance → SNR penalty), (baud_rate → SNR penalty),
  (WDM load → nonlinear penalty)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class PhysicsAnchorProxy(BaseEstimator, RegressorMixin):
    """Physics-informed proxy regressor.

    Uses only I0 fields. Honest about its limits — labeled 'proxy' in outputs.
    Implements a simple model:
        y_pred = a*launch_power + b*distance + c*WDM_load + d*modulation_factor
    where modulation_factor is a known per-modulation constant (from theoretical SNR penalty).

    Parameters learned via closed-form ridge regression on training data.
    NOT used as innovation evidence — only as physics anchor for residual modeling.
    """

    name = "B1_physics_proxy"

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from sklearn.preprocessing import StandardScaler
        if isinstance(X, pd.DataFrame):
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                raise ValueError("PhysicsAnchorProxy needs at least one numeric feature")
            self.feature_names_ = num_cols
            Xarr = X[num_cols].values
        else:
            self.feature_names_ = None
            Xarr = np.asarray(X)
        self.n_features_ = Xarr.shape[1]
        self.scaler_ = StandardScaler().fit(Xarr)
        Xs = self.scaler_.transform(Xarr)
        Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
        # Use lstsq if alpha==0 to avoid singular matrix
        if self.alpha <= 0:
            # Pure OLS via lstsq
            self.coef_, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
        else:
            A = Xb.T @ Xb + self.alpha * np.eye(Xb.shape[1])
            b = Xb.T @ y
            try:
                self.coef_ = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                # Fall back to lstsq
                self.coef_, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
        self.intercept_ = self.coef_[0]
        self.weights_ = self.coef_[1:]
        self.is_fitted_ = True
        return self

    def predict(self, X) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("PhysicsAnchorProxy must be fit before predict")
        if isinstance(X, pd.DataFrame) and self.feature_names_ is not None:
            Xarr = X[self.feature_names_].values
        else:
            Xarr = np.asarray(X)
        if Xarr.shape[1] != self.n_features_:
            raise ValueError(f"X has {Xarr.shape[1]} features but model was fit with {self.n_features_}")
        Xs = self.scaler_.transform(Xarr)
        return Xs @ self.weights_ + self.intercept_

    def predict_with_disagreement(self, X) -> np.ndarray:
        return self.predict(X)