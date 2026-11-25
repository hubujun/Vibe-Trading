"""crypto VOLUME: volume-weighted mean reversion versus rolling VWAP."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_mean_reversion",
    "nickname": "成交量加权均价回归",
    "theme": ["volume"],
    "formula_latex": "\\operatorname{rank}\\left(\\operatorname{decay}_{5}\\left(\\operatorname{rank}\\left(\\frac{C}{\\operatorname{VWAP}_{20}}-1\\right)\\cdot\\left(\\operatorname{tsrank}_{20}(V)-0.5\\right)\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Distance from rolling volume-weighted average price, conditioned on recent volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    pv_mean = ts_mean(close * volume, 20)
    volume_mean = ts_mean(volume, 20)
    vwap20 = safe_div(pv_mean, volume_mean + 1e-12)

    distance = safe_div(close, vwap20 + 1e-12) - 1.0
    distance_rank = rank(distance)
    volume_rank = ts_rank(volume, 20)

    raw = distance_rank * (volume_rank - 0.5)
    smoothed = decay_linear(raw, 5)
    return rank(smoothed)