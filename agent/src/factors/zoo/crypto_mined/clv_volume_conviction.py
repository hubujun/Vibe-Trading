"""crypto MICROSTRUCTURE: close-location value weighted by volume conviction."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_rank, zscore

__alpha_meta__ = {
    "id": "crypto_mined_clv_volume_conviction",
    "nickname": "CLV量能确认",
    "theme": ["microstructure", "volume"],
    "formula_latex": "zscore\\left(ts\\_mean\\left(CLV_t \\cdot \\left(ts\\_rank\\left(\\frac{Vol_t}{ts\\_mean(Vol,20)},20\\right)-0.5\\right),5\\right)\\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 45,
    "notes": "Buying-pressure close location weighted by relative volume rank, smoothed and cross-sectionally standardized.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-confirmed close-location pressure aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    price_range = high - low
    clv = safe_div((close - low) - (high - close), price_range)

    rel_volume = safe_div(volume, ts_mean(volume, 20))
    volume_conviction = ts_rank(rel_volume, 20) - 0.5

    conviction = clv * volume_conviction
    smoothed = ts_mean(conviction, 5)

    return zscore(smoothed)