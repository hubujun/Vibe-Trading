"""crypto VOLATILITY: short-horizon intraday range reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_intraday_range_reversal",
    "nickname": "Intraday Range Reversal",
    "theme": ["volatility", "reversal"],
    "formula_latex": "-\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\frac{H_t-L_t}{C_t},5\\right)\\right)",
    "columns_required": ["high", "low", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 5,
    "notes": "Negative cross-sectional rank of the 5-day average intraday high-low range scaled by close.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a reversal factor that fades persistently wide intraday ranges."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    range_pct = safe_div(high - low, close)
    avg_range = ts_mean(range_pct, 5)
    return -rank(avg_range)