"""crypto REVERSAL: volatility-scaled short-term reversal with volume weighting."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_vol_scaled_reversal",
    "nickname": "Volatility Scaled Reversal",
    "theme": ["reversal", "volatility"],
    "formula_latex": "\\frac{-\\mathrm{ret}_t \\cdot \\frac{volume}{\\mathrm{ts\\_mean}(volume, 10)}}{\\mathrm{ts\\_std}(\\mathrm{ret}, 10)}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 10,
    "notes": "Short-term reversal of daily returns, weighted by volume, and scaled by 10-day volatility.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volatility-scaled reversal factor aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    delta1 = delta(close, 1)
    prev_close = close - delta1
    ret = safe_div(delta1, prev_close)
    vol = ts_std(ret, 10)
    vol_ma = ts_mean(volume, 10)
    volume_ratio = safe_div(volume, vol_ma)
    reversal = -ret * volume_ratio
    factor = safe_div(reversal, vol)
    return factor.reindex_like(close)