"""Structured logging configuration for RE:PLAY."""

from __future__ import annotations
import logging
import sys
from pathlib import Path
from typing import Optional
from replay.core.config import LoggingConfig, find_project_root


def setup_logging(
    config: Optional[LoggingConfig] = None,
    log_dir: Optional[Path | str] = None,
) -> logging.Logger:
    """Configure console and file logging handlers."""
    cfg = config or LoggingConfig()
    level = getattr(logging, cfg.level.upper(), logging.INFO)

    root_logger = logging.getLogger("replay")
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if cfg.console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if cfg.file:
        target_dir = Path(log_dir) if log_dir else find_project_root() / "outputs" / "logs"
        target_dir.mkdir(parents=True, exist_ok=True)
        log_file = target_dir / cfg.filename

        try:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except Exception as e:
            root_logger.warning(f"Could not initialize file log handler at {log_file}: {e}")

    return root_logger
