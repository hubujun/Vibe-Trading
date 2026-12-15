"""crypto QUALITY: volatility-adjusted trend strength."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_rank, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_volatility_adjusted_trend",
    "nickname": "波动调整趋势质量",
    "theme": ["momentum", "quality", "volatility"],
    "formula_latex": "\\mathrm{ts\\_rank}_{20}\\left(\\frac{\\mathrm{ts\\_mean}_{10}(r_t)}{\\mathrm{ts\\_std}_{20}(r_t)}\\right)",
    "columns_required": ["close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 40,
    "notes": "10-bar mean return divided by 20-bar return volatility, then time-series ranked.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volatility-adjusted trend quality rank aligned to close."""
    close = panel["close"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    trend = ts_mean(ret, 10)
    vol = ts_std(ret, 20)
    quality = safe_div(trend, vol)
    return ts_rank(quality, 20)