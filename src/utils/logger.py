"""
Centralized Logging Utility.

Configures formatted loggers for both console output and persistent file logging,
ensuring all experiment operations, warnings, and error messages are tracked.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from src.config import LOGS_DIR


def get_logger(
    name: str = "FakeNewsRobustness",
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Initializes and returns a configured logger instance.

    Args:
        name: Name of the logger module.
        log_file: Path to write log output. Defaults to `outputs/logs/pipeline.log`.
        level: Logging verbosity level (e.g. logging.INFO, logging.DEBUG).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if logger was already created
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console stream handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    # File handler
    if log_file is None:
        log_file = LOGS_DIR / "pipeline.log"

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    logger.addHandler(file_handler)

    return logger
