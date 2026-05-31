"""
Shared logging configuration for the ScrapeCoder pipeline.

Usage:
    from scrapecoder.logging_config import get_logger

    # Console-only (short-lived scripts like quality_filter, benchmark)
    log = get_logger("quality_filter")

    # Console + rotating file (long-running scripts like collectors, judge)
    log = get_logger("stackoverflow_collector", log_to_file=True, subdir="collectors")
"""

import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
LOG_ROOT = PROJECT_ROOT / "logs"

_CONSOLE_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_FILE_FORMAT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
_DATE_FORMAT_CONSOLE = "%H:%M:%S"
_DATE_FORMAT_FILE = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_to_file: bool = False,
    subdir: str = "misc",
    level: int = logging.DEBUG,
) -> logging.Logger:
    """
    Return a named logger with a console handler (INFO) and optionally
    a rotating file handler (DEBUG).

    Args:
        name:        Logger name (typically the script/module name).
        log_to_file: If True, write DEBUG+ logs to a timestamped rotating file.
        subdir:      Subdirectory inside logs/ (e.g. "collectors", "eval").
        level:       Root logger level (default DEBUG; handlers filter further).
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured — avoid duplicate handlers on reimport

    logger.setLevel(level)

    # Console handler — INFO and above, concise format
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(
        logging.Formatter(_CONSOLE_FORMAT, datefmt=_DATE_FORMAT_CONSOLE)
    )
    logger.addHandler(console)

    # File handler — DEBUG and above, verbose format, rotating
    if log_to_file:
        log_dir = LOG_ROOT / subdir
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"{name}_{timestamp}.log"

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=50 * 1024 * 1024,  # 50 MB per file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT_FILE)
        )
        logger.addHandler(file_handler)
        logger.info("Log file: %s", log_path)

    return logger
