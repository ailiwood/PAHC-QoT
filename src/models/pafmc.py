"""PAFMC committee — physics + multi-TFM with combination strategies.

Combines:
- physics anchor (B1 proxy or full GN/GNPy)
- multi-TFM (TabPFN v3, TabICL, TabDPT, Mitra via AutoGluon)
- optional combination methods: uniform_mean, median, nonnegative_ridge, simplex_constrained_stacking
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Callable, Optional
from src.models.base import BaseRegressor


class PAFMCCommittee(BaseRegressor):
    """Physics-Anchored Foundation-Model Committee.

    `physics_anchor`: a regressor that predicts y_phy(x)
    `members`: list of (BaseRegressor, name) tuples
    `combination_method`: one of 'uniform_mean', 'median', 'nonnegative_ridge', 'simplex_constrained_stacking'
    `residual_mode`: 'direct_target' | 'physics_residual' | 'hybrid'
    """

    name = "PAFMC_committee"

    def __init__(
        self,
        physics_anchor,
        members: list,
        combination_method: str = "uniform_mean",
        residual_mode: str = "hybrid",
        alpha_hybrid: float = 0.5,
    ):
        super().__init__()
        self.physics_anchor = physics_anchor
        self.members = members  # list of (model, name)
        self.combination_method = combination_method
        self.residual_mode = residual_mode
        self.alpha_hybrid = alpha_hybrid

    def fit(self, X, y, **fit_kwargs):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        # Fit physics anchor first
        self.physics_anchor.fit(X, y)
        y_phy = self.physics_anchor.predict(X)
        if self.residual_mode in ("physics_residual", "hybrid"):
            y_resid = y - y_phy
        else:
            y_resid = y
        # Fit each TFM member
        self.member_preds_train_ = []
        self.member_models_ = []
        for model, name in self.members:
            model.fit(X, y_resid if self.residual_mode != "direct_target" else y)
            pred = model.predict(X)
            self.member_preds_train_.append(pred)
            self.member_models_.append((model, name))
        # Fit combination weights if applicable
        if self.combination_method in ("nonnegative_ridge", "simplex_constrained_stacking"):
            self._fit_combination_weights(y if self.residual_mode != "physics_residual" else y_resid)
        else:
            self.combination_weights_ = np.ones(len(self.members)) / len(self.members)
        self.is_fitted_ = True
        return self

    def _fit_combination_weights(self, y_target):
        from scipy.optimize import minimize
        preds = np.array(self.member_preds_train_)  # (n_models, n_samples)
        n_models = preds.shape[0]
        if self.combination_method == "nonnegative_ridge":
            # NNLS with L2 reg
            from scipy.optimize import nnls
            # Solve min ||y - W^T P||_2 s.t. W >= 0
            W, _ = nnls(preds.T, y_target)
            self.combination_weights_ = W / max(W.sum(), 1e-9)
        elif self.combination_method == "simplex_constrained_stacking":
            # Minimize MSE s.t. sum(W) = 1, W >= 0
            def loss(W):
                return float(np.mean((y_target - W @ preds) ** 2))
            cons = [{"type": "eq", "fun": lambda W: W.sum() - 1.0}]
            bounds = [(0.0, 1.0)] * n_models
            x0 = np.ones(n_models) / n_models
            r = minimize(loss, x0, constraints=cons, bounds=bounds, method="SLSQP")
            self.combination_weights_ = r.x

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("PAFMCCommittee must be fit before predict")
        # If X is numpy and physics was fit on DataFrame, derive DataFrame with same columns
        if not isinstance(X, pd.DataFrame) and self.physics_anchor.feature_names_ is not None:
            X = pd.DataFrame(X, columns=self.physics_anchor.feature_names_)
        elif isinstance(X, pd.DataFrame) and self.physics_anchor.feature_names_ is not None:
            X = X[self.physics_anchor.feature_names_]
        y_phy = self.physics_anchor.predict(X)
        # Each member predicts residual (or direct)
        member_preds = []
        for model, _ in self.member_models_:
            pred = model.predict(X)
            member_preds.append(pred)
        member_preds = np.array(member_preds)
        # Combine residuals
        if self.combination_method == "uniform_mean":
            y_resid = np.mean(member_preds, axis=0)
        elif self.combination_method == "median":
            y_resid = np.median(member_preds, axis=0)
        elif self.combination_method in ("nonnegative_ridge", "simplex_constrained_stacking"):
            y_resid = self.combination_weights_ @ member_preds
        else:
            raise ValueError(f"Unknown combination_method: {self.combination_method}")
        # Final prediction based on residual_mode
        if self.residual_mode == "direct_target":
            return y_resid
        elif self.residual_mode == "physics_residual":
            return y_phy + y_resid
        elif self.residual_mode == "hybrid":
            direct_mean = np.mean(member_preds, axis=0)  # committee direct prediction
            return self.alpha_hybrid * direct_mean + (1 - self.alpha_hybrid) * (y_phy + y_resid)
        else:
            raise ValueError(f"Unknown residual_mode: {self.residual_mode}")

    def predict_with_disagreement(self, X):
        """Return member predictions for PAFMC acquisition score."""
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        member_preds = []
        for model, _ in self.member_models_:
            member_preds.append(model.predict(X))
        return np.array(member_preds)  # (n_models, n_query)