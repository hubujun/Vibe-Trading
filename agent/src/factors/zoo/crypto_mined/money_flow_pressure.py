"""crypto VOLUME: volume-weighted close-location money-flow pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_money_flow_pressure",
    "nickname": "资金流压力",
    "theme": ["volume"],
    "formula_latex": (
        "\\frac{1}{n}\\sum_{i=0}^{n-1} "
        "\\frac{2c_{t-i} - h_{t-i} - l_{t-i}}"
        "{h_{t-i} - l_{t-i}}\\, v_{t-i}"
    ),
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": (
        "Smoothed close-location value ((2c-h-l)/(h-l), in [-1, 1]) scaled by "
        "volume. Positive pressure means closes near highs on heavy volume "
        "(accumulation); negative means closes near lows (distribution)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 20-bar mean of volume-weighted close-location value."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    rng = high - low
    clv = safe_div((close - low) - (high - close), rng)
    money_flow = clv * volume
    return ts_mean(money_flow, 20)