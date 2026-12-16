"""crypto VOLUME: volume-weighted short-term price momentum."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_momentum",
    "nickname": "成交量加权动量",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{zscore}\\left(\\frac{\\mathrm{ts\\_mean}(\\Delta C_t \\cdot V_t, 10)}{\\mathrm{ts\\_mean}(V_t, 10)}\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 11,
    "notes": "Rolling volume-weighted price change, cross-sectionally z-scored.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-weighted price momentum aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    price_change = delta(close, 1)
    weighted_change = ts_mean(price_change * volume, 10)
    volume_mean = ts_mean(volume, 10)

    vw_momentum = safe_div(weighted_change, volume_mean)
    return zscore(vw_momentum)