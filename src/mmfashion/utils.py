"""Small shared helpers: logging, seeding, JSON I/O."""

from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a concise format."""
    root = logging.getLogger()
    if getattr(root, "_mmfashion_configured", False):
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(handler)
    root.setLevel(level)
    root._mmfashion_configured = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    """Return a logger with the project format applied."""
    setup_logging()
    return logging.getLogger(name)


def seed_everything(seed: int) -> None:
    """Seed python, numpy (torch is seeded lazily where it is used)."""
    random.seed(seed)
    np.random.seed(seed)


def save_json(path: str | Path, payload: Any) -> Path:
    """Pretty-print ``payload`` to UTF-8 JSON and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def log_written(logger: logging.Logger, what: str, *paths: Path) -> None:
    """Log where step outputs were written."""
    for p in paths:
        logger.info("%s -> %s", what, p)
