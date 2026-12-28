"""
src/logger.py
Central logging setup. Usage:
    from src.logger import get_logger
    logger = get_logger(__name__)
"""
import logging
from logging.handlers import RotatingFileHandler

import config

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger (console + rotating file)."""
    logger = logging.getLogger(name)

    # Streamlit reruns scripts often; avoid adding handlers twice.
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # If the log file cannot be created, keep console logging only.
        logger.warning("File logging disabled (cannot write to %s)", config.LOG_FILE)

    logger.propagate = False
    return logger