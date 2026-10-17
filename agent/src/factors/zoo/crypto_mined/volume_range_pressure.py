"""crypto VOLUME: volume-weighted intraday range pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_pressure",
    "nickname": "量价振幅压力",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left( \\mathrm{ts\\_rank}\\left( \\frac{high-low}{close} \\cdot \\frac{volume}{\\mathrm{ts\\_mean}(volume,20)}, 20 \\right) \\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 39,
    "notes": "Time-series rank of volume-weighted intraday range, then cross-sectional rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of volume-weighted intraday range pressure."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    vol_mean = ts_mean(volume, 20)
    vol_ratio = safe_div(volume, vol_mean)
    intraday_range = safe_div(high - low, close)
    raw = intraday_range * vol_ratio
    ts_score = ts_rank(raw, 20)
    return rank(ts_score)