"""Dynamic Tariff Pricing Agent utilities."""

from __future__ import annotations

import numpy as np


BASE_TARIFF = 15.0
MIN_TARIFF = 12.0
MAX_TARIFF = 20.0


def smooth_dynamic_tariff(
    utilization: float,
    congestion_score: float = 0.0,
    alpha: float = 4.0,
    beta: float = 3.0,
) -> float:
    """Calculate a capped dynamic tariff from utilization and congestion."""
    raw_tariff = BASE_TARIFF + alpha * (utilization - 0.50) + beta * congestion_score
    return float(np.clip(raw_tariff, MIN_TARIFF, MAX_TARIFF))


def revenue_gain_pct(new_revenue: float, old_revenue: float) -> float:
    """Calculate revenue gain percentage."""
    if old_revenue == 0:
        return np.nan
    return ((new_revenue - old_revenue) / old_revenue) * 100
