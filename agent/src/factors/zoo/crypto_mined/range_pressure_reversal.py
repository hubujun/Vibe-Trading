"""crypto REVERSAL: range-positioned short-term reversal with volume confirmation."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_pressure_reversal",
    "nickname": "区间压力反转",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\mathrm{TSMean}_5\\left(\\frac{\\Delta close}{close_{t-1}} \\cdot \\left(\\frac{close-low}{high-low}-0.5\\right) \\cdot (0.5+\\mathrm{Rank}(volume))\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": "Short-term reversal conditioned on intraday range location and cross-sectional volume rank; high-volume extremes are faded.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    range_pos = safe_div(close - low, high - low) - 0.5
    vol_rank = rank(volume) - 0.5
    raw = -ret1 * range_pos * (0.5 + vol_rank)
    return ts_mean(raw, 5)