"""Logging configuration for the preprocessing pipeline."""

import logging
import sys
from typing import Optional


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure and return the root logger for the preprocessing pipeline.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR). Defaults to INFO.

    Returns:
        Configured root logger instance.
    """
    log_level = getattr(logging, (level or "INFO").upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    logger = logging.getLogger("dataset_preprocessing")
    logger.setLevel(log_level)
    return logger
