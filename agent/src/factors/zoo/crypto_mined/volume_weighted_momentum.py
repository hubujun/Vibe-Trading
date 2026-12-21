"""crypto VOLUME: volume-weighted momentum."""

from __future__ import annotations

import pandas as pd

from src.factors.base import (
    decay_linear,
    delta,
    rank,
    safe_div,
    ts_rank,
)

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_momentum",
    "nickname": "成交量加权动量",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{decay}_{10}\\left(\\frac{\\Delta C_t}{C_{t-1}} \\cdot \\mathrm{ts\\_rank}_{20}(V_t)\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 30,
    "notes": "Daily return weighted by 20-day volume percentile rank, smoothed with 10-day linear decay, then cross-sectionally ranked. Amplifies high-volume price moves.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    vol_rank = ts_rank(volume, 20)
    weighted = ret * vol_rank
    smoothed = decay_linear(weighted, 10)
    return rank(smoothed)