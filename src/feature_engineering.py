"""Feature engineering helpers for EV demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add weekday, weekend, and peak-hour features."""
    result = df.copy()
    if {"year", "month", "day"}.issubset(result.columns):
        result["date"] = pd.to_datetime(result[["year", "month", "day"]])
        result["weekday"] = result["date"].dt.dayofweek
        result["is_weekend"] = (result["weekday"] >= 5).astype(int)
    if "hour" in result.columns:
        result["is_peak_hour"] = result["hour"].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    return result


def add_operational_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create utilization, congestion, and queue proxy features."""
    result = df.copy()
    result = result[result["count"] > 0].copy()
    result["utilization_rate"] = result["occupancy"] / result["count"]
    result["congestion_index"] = result["occupancy"] / result["count"]
    result["queue_proxy"] = np.maximum(result["occupancy"] - result["count"], 0)
    return result


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe historical demand features by station."""
    result = df.sort_values(["station_id", "timestamp"]).copy()
    result["lag_1_volume"] = result.groupby("station_id")["volume"].shift(1)
    result["lag_6_volume"] = result.groupby("station_id")["volume"].shift(6)
    result["rolling_6_volume"] = result.groupby("station_id")["volume"].transform(
        lambda series: series.shift(1).rolling(window=6, min_periods=2).mean()
    )
    result["rolling_24_volume"] = result.groupby("station_id")["volume"].transform(
        lambda series: series.shift(1).rolling(window=24, min_periods=6).mean()
    )
    return result
