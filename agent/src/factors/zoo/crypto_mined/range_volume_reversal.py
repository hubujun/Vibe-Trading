"""crypto REVERSAL: intraday range and volume reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_volume_reversal",
    "nickname": "振幅量能反转",
    "theme": ["reversal", "volatility", "volume"],
    "formula_latex": "-\\frac{1}{5}\\sum_{i=0}^{4} \\frac{H_{t-i}-L_{t-i}}{C_{t-i}} \\cdot \\frac{V_{t-i}}{\\mathrm{mean}(V,20)_{t-i}}",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative 5-day average of intraday range times relative volume; high range with high volume predicts reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return range-volume reversal factor aligned to close index."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)
    intraday_range = safe_div(high - low, close)
    vol_ma = ts_mean(volume, 20)
    rel_vol = safe_div(volume, vol_ma)
    range_vol = intraday_range * rel_vol
    return -ts_mean(range_vol, 5)