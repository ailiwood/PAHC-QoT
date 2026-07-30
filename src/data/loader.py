"""HHI data loading skeleton — will be filled when data structure is known.

Currently: placeholder for CSV/Parquet loaders; will adapt once Stage 1 reveals fields.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd


def load_hhi_raw(interim_path: Path) -> dict[str, pd.DataFrame]:
    """Load all HHI files from interim dir. Returns dict of file_name -> DataFrame.

    Will be specialized once Stage 1 reveals file structure.
    """
    out = {}
    for p in sorted(interim_path.rglob("*")):
        if p.suffix.lower() == ".csv":
            out[p.name] = pd.read_csv(p)
        elif p.suffix.lower() == ".parquet":
            out[p.name] = pd.read_parquet(p)
    return out


def get_target_field(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name from a list of candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    return None