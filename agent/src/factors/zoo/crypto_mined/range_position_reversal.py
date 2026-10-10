"""crypto REVERSAL: intraday range position reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_position_reversal",
    "nickname": "区间位置反转",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\frac{\\mathrm{close} - (\\mathrm{high}+\\mathrm{low})/2}{\\mathrm{high}-\\mathrm{low}}, 5\\right)\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 5,
    "notes": "Cross-sectional reversal of the average close location inside the high-low range.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negative cross-sectional rank of smoothed range position."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)

    midpoint = (high + low) / 2.0
    range_ = high - low
    position = safe_div(close - midpoint, range_)
    smoothed = ts_mean(position, 5)
    return rank(-smoothed)