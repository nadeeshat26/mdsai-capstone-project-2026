"""Consistent logger setup for scripts."""

from __future__ import annotations

import logging


def get_logger(name: str = "ctfilter", level: int = logging.INFO) -> logging.Logger:
    """Return a logger with a single stream handler and a timestamped format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
