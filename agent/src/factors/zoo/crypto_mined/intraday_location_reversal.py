"""crypto REVERSAL: intraday close location deviation reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_intraday_location_reversal",
    "nickname": "日内位置反转",
    "theme": ["reversal"],
    "formula_latex": "\\mathrm{rank}\\left(-\\left(\\frac{C-L}{H-L}-\\mathrm{ts\\_mean}\\left(\\frac{C-L}{H-L},10\\right)\\right)\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 10,
    "notes": "Negative cross-sectional rank of current close location within high-low range relative to its 10-bar mean.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of negative close-location deviation."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex_like(close)
    low = panel["low"].astype(float).reindex_like(close)

    location = safe_div(close - low, high - low)
    location_mean = ts_mean(location, 10)
    deviation = location - location_mean
    return rank(-deviation)