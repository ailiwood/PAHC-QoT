"""Logging setup with consistent format."""
from __future__ import annotations
import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str,
    log_file: Path | None = None,
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """Create or get a logger with optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def log_run_start(logger: logging.Logger, run_id: str, info: dict) -> None:
    logger.info(f"=== RUN START: {run_id} ===")
    for k, v in info.items():
        logger.info(f"  {k}: {v}")
    logger.info(f"  timestamp: {datetime.utcnow().isoformat()}")


def log_run_end(logger: logging.Logger, run_id: str, status: str = "OK") -> None:
    logger.info(f"=== RUN END: {run_id} status={status} ===")