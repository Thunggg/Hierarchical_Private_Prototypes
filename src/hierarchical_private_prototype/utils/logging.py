"""Package logger configuration (library code never prints)."""
from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under ``hierarchical_private_prototype``."""
    if not name.startswith("hierarchical_private_prototype"):
        name = f"hierarchical_private_prototype.{name}"
    return logging.getLogger(name)


def configure(level: str | int = "INFO", logfile: str | None = None) -> None:
    """Configure root package logging once for CLI entry points."""
    root = logging.getLogger("hierarchical_private_prototype")
    root.setLevel(level)
    root.propagate = False
    logging.getLogger("absl").setLevel(logging.ERROR)
    if not root.handlers:
        handler: logging.Handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(handler)
    if logfile:
        file_handler = logging.FileHandler(logfile, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
