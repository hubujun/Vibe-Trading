"""crypto REVERSAL: volatility-scaled short-term reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, delta, rank, safe_div, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_vol_scaled_reversal",
    "nickname": "Volatility Scaled Reversal",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\operatorname{rank}\\left(\\frac{C_t/C_{t-5}-1}{\\sigma_{10}(r_t)}\\right)",
    "columns_required": ["close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 12,
    "notes": "Five-day reversal normalized by ten-day realized volatility, then cross-sectionally ranked and smoothed.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volatility-scaled short-term reversal factor."""
    close = panel["close"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    ret5 = safe_div(close - close.shift(5), close.shift(5))
    vol10 = ts_std(ret1, 10)

    reversal = -safe_div(ret5, vol10)
    raw = rank(reversal) - 0.5
    return decay_linear(raw, 5)