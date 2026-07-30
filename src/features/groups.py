"""Configuration group reconstruction.

Stage 1 will use this to compute group_key for each record.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Callable


def make_group_key(
    df: pd.DataFrame,
    fields: list[str],
    sep: str = "|",
) -> pd.Series:
    """Concatenate specified fields with sep to form a group_key Series."""
    if not fields:
        raise ValueError("fields list must not be empty")
    out = df[fields[0]].astype(str)
    for f in fields[1:]:
        out = out + sep + df[f].astype(str)
    return out


def group_counts(df: pd.DataFrame, group_col: str = "group_key") -> pd.Series:
    """Return Series: group -> count, sorted descending."""
    return df[group_col].value_counts().sort_values(ascending=False)


def filter_min_groups(df: pd.DataFrame, group_col: str, min_n: int = 2) -> pd.DataFrame:
    """Drop groups with fewer than min_n records (likely noise / repeats)."""
    counts = df[group_col].value_counts()
    keep = counts[counts >= min_n].index
    return df[df[group_col].isin(keep)].copy()


def stratified_group_split(
    group_keys: pd.Series,
    dev_frac: float = 0.6,
    cal_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 20260727,
) -> dict[str, set]:
    """Split groups (not rows) into development / calibration / outer test sets.

    Returns dict: {'dev': set of groups, 'cal': ..., 'outer_test': ...}
    """
    assert abs(dev_frac + cal_frac + test_frac - 1.0) < 1e-6, "fractions must sum to 1"
    rng = np.random.default_rng(seed)
    groups = sorted(set(group_keys))
    rng.shuffle(groups)
    n = len(groups)
    n_dev = int(round(n * dev_frac))
    n_cal = int(round(n * cal_frac))
    return {
        "dev": set(groups[:n_dev]),
        "cal": set(groups[n_dev : n_dev + n_cal]),
        "outer_test": set(groups[n_dev + n_cal :]),
    }