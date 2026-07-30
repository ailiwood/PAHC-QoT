"""Active probing strategies for the offline replay protocol.

Five strategies from the frozen protocol §7.4:
1. stratified_random
2. maximin_or_kcenter_coverage
3. GPR_variance
4. best_single_model_uncertainty
5. PAFMC_committee_score

All take the same interface:
    select_next(X_pool, X_support, y_support, model_oracle, **kwargs) -> idx_into_X_pool

Replay protocol (per frozen protocol §7.5):
- Start from same initial support set
- Each round: only reveal label for selected point
- Save step choices and metrics
"""
from __future__ import annotations
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


def _diversity_maximin(X_pool, X_support):
    """Maximin: select the point with maximum min-distance to existing support."""
    if len(X_support) == 0:
        # Pick center of mass
        return int(np.argmin(np.linalg.norm(X_pool - X_pool.mean(axis=0), axis=1)))
    dists = np.min(np.linalg.norm(X_pool[:, None] - X_support[None, :], axis=2), axis=1)
    return int(np.argmax(dists))


def stratified_random(X_pool, X_support, y_support, rng, n_strata: int = 5):
    """Stratified random: bin pool into n_strata, sample uniformly per stratum."""
    if len(X_pool) == 0:
        return -1
    # Use first feature for stratification
    feat = X_pool[:, 0]
    bins = np.linspace(feat.min(), feat.max() + 1e-9, n_strata + 1)
    strata = np.digitize(feat, bins) - 1
    out = []
    for s in range(n_strata):
        idx_s = np.where(strata == s)[0]
        if len(idx_s) > 0:
            out.append(int(rng.choice(idx_s)))
    return int(rng.choice(out))


def maximin_coverage(X_pool, X_support, y_support, rng):
    return _diversity_maximin(X_pool, X_support)


def gpr_variance(X_pool, X_support, y_support, rng, kernel=None):
    """Fit GPR on support, return idx with max predicted std."""
    if kernel is None:
        kernel = Matern(nu=2.5)
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, random_state=42)
    try:
        gpr.fit(X_support, y_support)
    except Exception:
        return _diversity_maximin(X_pool, X_support)
    _, std = gpr.predict(X_pool, return_std=True)
    return int(np.argmax(std))


def best_single_model_uncertainty(X_pool, X_support, y_support, rng, model_predict_with_std):
    """Use a model that provides predictive std; return idx with max std."""
    try:
        out = model_predict_with_std(X_pool)
        std = out["std"]
    except Exception:
        return _diversity_maximin(X_pool, X_support)
    return int(np.argmax(std))


def pafmc_committee_score(X_pool, X_support, y_support, rng,
                          committee_predict_with_quantiles,
                          physics_anchor_predict,
                          alpha=1.0, beta=1.0, gamma=1.0, delta=1.0):
    """PAFMC acquisition score.

    A(x) = alpha * U_disagreement + beta * U_quantile + gamma * D_coverage + delta * |committee - physics|

    committee_predict_with_quantiles(X) returns dict with mean + quantile interval width
    physics_anchor_predict(X) returns scalar prediction per row
    """
    out = committee_predict_with_quantiles(X_pool)
    mean_c = out["mean"]
    width_q = out["interval_width"]  # e.g., q90 - q10
    # Disagreement: span across committee members
    if "member_preds" in out:
        member_preds = out["member_preds"]  # (n_models, n_pool)
        disagreement = np.std(member_preds, axis=0)
    else:
        disagreement = width_q

    # Coverage distance
    if len(X_support) > 0:
        d_cov = np.min(np.linalg.norm(X_pool[:, None] - X_support[None, :], axis=2), axis=1)
        # Convert "maximin-friendly" to "exploit edges": negate so far points get high score
        # Actually we want FAR points to be selected (max distance)
    else:
        d_cov = np.linalg.norm(X_pool - X_pool.mean(axis=0), axis=1)

    # Physics disagreement
    y_phy = physics_anchor_predict(X_pool)
    phy_disagreement = np.abs(mean_c - y_phy)

    score = alpha * disagreement + beta * width_q + gamma * d_cov + delta * phy_disagreement
    return int(np.argmax(score))


STRATEGY_REGISTRY = {
    "stratified_random": stratified_random,
    "maximin_or_kcenter_coverage": maximin_coverage,
    "GPR_variance": gpr_variance,
    "best_single_model_uncertainty": best_single_model_uncertainty,
    "PAFMC_committee_score": pafmc_committee_score,
}