"""Random seed management for reproducibility."""
from __future__ import annotations
import os
import random
import numpy as np


def set_global_seed(seed: int, deterministic_torch: bool = True) -> dict:
    """Set seed for Python, NumPy; optionally torch.

    Returns a dict of seed values actually set.
    """
    info = {"python_random": seed, "numpy": seed}
    random.seed(seed)
    np.random.seed(seed)

    torch_info = _set_torch_seed(seed, deterministic=deterministic_torch)
    info.update(torch_info)

    # os.environ for hashing
    os.environ["PYTHONHASHSEED"] = str(seed)
    return info


def _set_torch_seed(seed: int, deterministic: bool = True) -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": "not_installed"}
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return {"torch": seed, "deterministic": deterministic, "cuda": torch.cuda.is_available()}


def make_seeds(n: int, base: int = 20260727) -> list[int]:
    """Return n deterministic master seeds (one per run).

    Master seeds are spaced 1 day apart in calendar days to ease debugging.
    """
    return [base + i for i in range(n)]