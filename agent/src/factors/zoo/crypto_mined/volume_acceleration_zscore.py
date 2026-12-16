"""crypto VOLUME: cross-sectional volume acceleration z-score."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_acceleration_zscore",
    "nickname": "成交量加速度",
    "theme": ["volume"],
    "formula_latex": (
        "\\mathrm{zscore}\\left("
        "\\frac{\\mathrm{ts\\_mean}(V,5)}"
        "{\\mathrm{ts\\_mean}(V,20)} - 1\\right)"
    ),
    "columns_required": ["volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Cross-sectional z-score of short-term volume acceleration relative to 20-bar average.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional z-score of volume acceleration."""
    volume = panel["volume"].astype(float)

    short_avg = ts_mean(volume, 5)
    long_avg = ts_mean(volume, 20)
    acceleration = safe_div(short_avg, long_avg) - 1.0

    return zscore(acceleration)