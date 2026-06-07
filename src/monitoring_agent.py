"""Monitoring and Learning Agent utilities."""

from __future__ import annotations

import pandas as pd


def update_pricing_parameters(
    alpha: float,
    beta: float,
    discount_strength: float,
    revenue_gain: float,
    congestion: float,
    off_peak_uplift: float,
    revenue_target: float = 3.0,
    congestion_target: float = 0.0,
    off_peak_target: float = 3.0,
) -> tuple[float, float, float]:
    """Apply a simple feedback rule to improve future tariff parameters."""
    if revenue_gain < revenue_target:
        alpha += 0.50
    if congestion > congestion_target:
        beta += 0.75
    if off_peak_uplift < off_peak_target:
        discount_strength += 0.20
    return alpha, beta, discount_strength


def feedback_table(records: list[dict]) -> pd.DataFrame:
    """Build a learning-episode table from recorded monitoring outputs."""
    return pd.DataFrame(records)
