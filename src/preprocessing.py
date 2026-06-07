"""Data loading and preprocessing helpers.

The notebook remains the primary competition artifact. These helpers mirror
the notebook's organization so the repository is easier to navigate and reuse.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_acn_sessions(path: Path) -> pd.DataFrame:
    """Load ACN session data from the provided Excel file."""
    return pd.read_excel(path)


def load_urbanev_matrix(path: Path) -> pd.DataFrame:
    """Load one UrbanEV matrix-style CSV file."""
    return pd.read_csv(path)


def clean_acn_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the core ACN cleanup used in the notebook."""
    cleaned = df[df["sessionID"].notna()].copy()
    for column in ["connectionTime", "doneChargingTime", "disconnectTime"]:
        if column in cleaned.columns:
            cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
    return cleaned
