"""Shared utilities for the EV dynamic tariff optimization project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"


def ensure_project_directories() -> None:
    """Create standard project output directories if they do not exist."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame to the reports/tables directory."""
    ensure_project_directories()
    output_path = TABLES_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path


def save_json(payload: dict[str, Any], path: Path) -> Path:
    """Save JSON with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    return path
