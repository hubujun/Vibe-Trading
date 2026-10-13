"""crypto VOLUME: Amihud-style range illiquidity."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_illiq",
    "nickname": "Volume Range Illiquidity",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{ts\\_mean}_{5}\\left(\\frac{H-L}{C\\cdot V}\\right)\\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 5,
    "notes": "Amihud-style illiquidity: high-low range per unit close and volume, smoothed over 5 days and cross-sectionally ranked.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the cross-sectional rank of smoothed range-per-volume impact."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    rel_range = safe_div(high - low, close)
    impact = safe_div(rel_range, volume)
    smoothed = ts_mean(impact, 5)
    return rank(smoothed)