"""crypto REVERSAL: intraday range-position mean reversion."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_position_reversal",
    "nickname": "区间位置反转",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\mathrm{mean}_{10}\\left(\\frac{C_t - L_t}{H_t - L_t} - 0.5\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 10,
    "notes": "Negative average position of close within the daily high-low range.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)

    range_ = high - low
    position = safe_div(close - low, range_)
    centered = position - 0.5

    return -ts_mean(centered, 10)