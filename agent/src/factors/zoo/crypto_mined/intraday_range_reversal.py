"""crypto REVERSAL: intraday close-location mean reversion."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_intraday_range_reversal",
    "nickname": "日内区间反转",
    "theme": ["reversal"],
    "formula_latex": r"\operatorname{rank}\left(-\operatorname{ts\_mean}_{5}\left(\frac{close-low}{high-low}-0.5\right)\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 2,
    "min_warmup_bars": 5,
    "notes": "Negative 5-day mean of close location within the daily high-low range; favors oversold closes.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of negative intraday close-location mean."""
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)

    close_loc = safe_div(close - low, high - low)
    centered_loc = close_loc - 0.5
    mean_loc = ts_mean(centered_loc, 5)
    return rank(-mean_loc)