"""Demand Prediction Agent utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class RegressionMetrics:
    """Container for regression evaluation metrics."""

    rmse: float
    mae: float
    r2: float


def evaluate_regression(y_true, y_pred) -> RegressionMetrics:
    """Evaluate demand forecasts with competition metrics."""
    return RegressionMetrics(
        rmse=float(mean_squared_error(y_true, y_pred) ** 0.5),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
    )


def build_metrics_table(model_name: str, metrics: RegressionMetrics) -> pd.DataFrame:
    """Return a single-row model comparison table."""
    return pd.DataFrame(
        {
            "Model": [model_name],
            "RMSE": [metrics.rmse],
            "MAE": [metrics.mae],
            "R2": [metrics.r2],
        }
    )
