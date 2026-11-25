"""crypto VOLATILITY: intraday range relative to close-to-close volatility."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_range_volatility_ratio",
    "nickname": "日内波幅与收盘波动率之比",
    "theme": ["volatility"],
    "formula_latex": "\\mathrm{rank}\\left(\\frac{\\mathrm{ts\\_mean}\\left(\\frac{H-L}{C}, 10\\right)}{\\mathrm{ts\\_std}\\left(\\frac{\\Delta C_1}{C}, 10\\right)}\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 10,
    "notes": "Cross-sectional rank of 10-day average intraday range scaled by 10-day close-to-close volatility.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].reindex_like(close).astype(float)
    low = panel["low"].reindex_like(close).astype(float)

    ret = safe_div(delta(close, 1), close)
    vol = ts_std(ret, 10)
    range_ratio = safe_div(high - low, close)
    avg_range = ts_mean(range_ratio, 10)
    factor = safe_div(avg_range, vol)
    return rank(factor)