"""crypto VOLUME: volume-confirmed close-location pressure with decay."""

import numpy as np
import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure_reversal",
    "nickname": "量能压力反转",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{decay\\_linear}\\left(\\frac{volume_t}{\\mathrm{ts\\_mean}(volume,20)_t}\\cdot\\left(\\frac{close_t-low_t}{high_t-low_t}-\\frac{high_t-close_t}{high_t-low_t}\\right),5\\right)",
    "columns_required": ["volume", "high", "low", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Volume-scaled close location pressure, smoothed; high volume near range extremes tends to mean-revert.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex_like(close)
    low = panel["low"].astype(float).reindex_like(close)
    volume = panel["volume"].astype(float).reindex_like(close)

    rng = high - low
    clv = safe_div((close - low) - (high - close), rng)
    rel_vol = safe_div(volume, ts_mean(volume, 20))
    raw = rel_vol * clv
    factor = decay_linear(raw, 5)
    factor = factor.reindex(index=close.index, columns=close.columns)
    return factor.replace([np.inf, -np.inf], np.nan)