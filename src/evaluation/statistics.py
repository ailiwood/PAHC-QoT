"""Statistical analysis: paired cluster bootstrap, Wilcoxon, Holm correction."""
from __future__ import annotations
import numpy as np
from scipy.stats import wilcoxon


def paired_cluster_bootstrap(
    diff_per_cluster: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 20260727,
    alpha: float = 0.05,
) -> dict:
    """Paired cluster bootstrap 95% CI on the mean difference.

    Resampling unit is the cluster (configuration group or outer task).
    diff_per_cluster: array of differences (length = n_clusters)
    Returns dict with mean_diff, ci_low, ci_high, n_clusters.
    """
    rng = np.random.default_rng(seed)
    n_clusters = len(diff_per_cluster)
    mean_diff = float(np.mean(diff_per_cluster))
    boot_means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        boot_means[b] = np.mean(diff_per_cluster[idx])
    ci_low = float(np.quantile(boot_means, alpha / 2))
    ci_high = float(np.quantile(boot_means, 1 - alpha / 2))
    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_clusters": n_clusters,
        "alpha": alpha,
    }


def wilcoxon_signed_rank(diff_per_cluster: np.ndarray) -> dict:
    """Wilcoxon signed-rank test on per-cluster differences."""
    diff = np.asarray(diff_per_cluster)
    diff = diff[diff != 0]  # Wilcoxon requires non-zero diffs
    if len(diff) < 6:
        return {"applicable": False, "reason": "n_clusters_lt_6"}
    try:
        stat, p = wilcoxon(diff, alternative="two-sided")
        return {"applicable": True, "stat": float(stat), "p_value": float(p), "n": int(len(diff))}
    except Exception as e:
        return {"applicable": False, "reason": f"{type(e).__name__}: {e}"}


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni correction for multiple comparisons.

    Returns adjusted p-values in same order as input.
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    cummax = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = (n - rank) * p
        cummax = max(cummax, adj)
        adjusted[orig_idx] = min(cummax, 1.0)
    return adjusted


def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Effect size: Cohen's d for paired samples."""
    diff = x - y
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return float("nan")
    return float(np.mean(diff) / sd)