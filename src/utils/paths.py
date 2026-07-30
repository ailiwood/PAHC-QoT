"""Project-wide path management. Single source of truth."""
from __future__ import annotations
from pathlib import Path
import os


# Project root: parent of src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Paths:
    """Lazy-evaluated project paths."""
    ROOT = PROJECT_ROOT

    @classmethod
    def data_raw_hhi(cls) -> Path:
        return cls.ROOT / "data" / "raw" / "hhi_datacloud"

    @classmethod
    def data_raw_experimental_01(cls) -> Path:
        return cls.ROOT / "data" / "raw" / "hhi_datacloud" / "experimental_dataset_01"

    @classmethod
    def data_raw_experimental_01_zip(cls) -> Path:
        return cls.data_raw_experimental_01() / "experimental_dataset_01.zip"

    @classmethod
    def data_interim_hhi(cls) -> Path:
        return cls.ROOT / "data" / "interim" / "hhi_datacloud"

    @classmethod
    def data_interim_experimental_01(cls) -> Path:
        return cls.data_interim_hhi() / "experimental_dataset_01"

    @classmethod
    def data_processed(cls) -> Path:
        return cls.ROOT / "data" / "processed"

    @classmethod
    def results_logs(cls) -> Path:
        return cls.ROOT / "results" / "logs"

    @classmethod
    def results_tables(cls) -> Path:
        return cls.ROOT / "results" / "tables"

    @classmethod
    def results_figures(cls) -> Path:
        return cls.ROOT / "results" / "figures"

    @classmethod
    def results_fact_cards(cls) -> Path:
        return cls.ROOT / "results" / "fact_cards"

    @classmethod
    def configs(cls) -> Path:
        return cls.ROOT / "configs"

    @classmethod
    def src(cls) -> Path:
        return cls.ROOT / "src"

    @classmethod
    def docs(cls) -> Path:
        return cls.ROOT / "docs"

    @classmethod
    def archive(cls) -> Path:
        return cls.ROOT / "archive"

    @classmethod
    def paper_latex(cls) -> Path:
        return cls.ROOT / "paper" / "latex"

    @classmethod
    def ensure_dirs(cls, *paths: Path) -> None:
        for p in paths:
            p.mkdir(parents=True, exist_ok=True)


def env_or_default(env_var: str, default: str) -> str:
    return os.environ.get(env_var, default)


PROJECT_ROOT_PATH = PROJECT_ROOT  # Alias for clarity