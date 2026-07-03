"""Run management utilities for organizing experiment outputs.

This module provides utilities for creating timestamped run folders
and configuring logging to save outputs in an organized structure.

Structure:
    data/runs/
    ├── compare/          # Outputs from compare_models.py
    │   └── 2024-01-15_14-30-00/
    │       ├── run.log
    │       ├── results.csv
    │       └── plots/
    └── prod/             # Outputs from run_pipeline.sh
        └── 2024-01-15_15-00-00/
            ├── run.log
            ├── results_summary.csv
            ├── predictions.csv
            └── plots/
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal


RunType = Literal["compare", "prod"]


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).resolve().parents[2]


def create_run_folder(run_type: RunType) -> Path:
    """Create a timestamped run folder.

    Args:
        run_type: Type of run ("compare" or "prod")

    Returns:
        Path to the created run folder
    """
    project_root = get_project_root()
    runs_dir = project_root / "data" / "runs" / run_type

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_folder = runs_dir / timestamp

    run_folder.mkdir(parents=True, exist_ok=True)

    plots_folder = run_folder / "plots"
    plots_folder.mkdir(exist_ok=True)

    return run_folder


def setup_run_logging(
    run_folder: Path, log_filename: str = "run.log", level: int = logging.INFO
) -> logging.Logger:
    """Set up logging to both console and file.

    Args:
        run_folder: Path to the run folder
        log_filename: Name of the log file
        level: Logging level

    Returns:
        Configured root logger
    """
    log_path = run_folder / log_filename

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    root_logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    root_logger.info(f"Run folder: {run_folder}")
    root_logger.info(f"Log file: {log_path}")

    return root_logger


def get_latest_run_folder(run_type: RunType) -> Path | None:
    """Get the most recent run folder for a given run type.

    Args:
        run_type: Type of run ("compare" or "prod")

    Returns:
        Path to the latest run folder, or None if no runs exist
    """
    project_root = get_project_root()
    runs_dir = project_root / "data" / "runs" / run_type

    if not runs_dir.exists():
        return None

    run_folders = sorted(runs_dir.iterdir(), reverse=True)
    if run_folders:
        return run_folders[0]
    return None


def list_runs(run_type: RunType) -> list[Path]:
    """List all run folders for a given run type.

    Args:
        run_type: Type of run ("compare" or "prod")

    Returns:
        List of run folder paths, sorted newest first
    """
    project_root = get_project_root()
    runs_dir = project_root / "data" / "runs" / run_type

    if not runs_dir.exists():
        return []

    return sorted([p for p in runs_dir.iterdir() if p.is_dir()], reverse=True)


class RunContext:
    """Context manager for a run that sets up logging and folder structure."""

    def __init__(self, run_type: RunType, log_filename: str = "run.log"):
        self.run_type = run_type
        self.log_filename = log_filename
        self.run_folder: Path | None = None
        self._original_handlers: list = []

    def __enter__(self) -> "RunContext":
        self.run_folder = create_run_folder(self.run_type)

        root_logger = logging.getLogger()
        self._original_handlers = root_logger.handlers.copy()

        setup_run_logging(self.run_folder, self.log_filename)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        root_logger = logging.getLogger()

        for handler in root_logger.handlers:
            handler.close()

        root_logger.handlers.clear()
        root_logger.handlers.extend(self._original_handlers)

        return False

    @property
    def plots_dir(self) -> Path:
        """Get the plots directory for this run."""
        if self.run_folder is None:
            raise RuntimeError("Run context not entered")
        return self.run_folder / "plots"

    def get_output_path(self, filename: str) -> Path:
        """Get the full path for an output file.

        Args:
            filename: Name of the output file

        Returns:
            Full path to the output file in the run folder
        """
        if self.run_folder is None:
            raise RuntimeError("Run context not entered")
        return self.run_folder / filename
