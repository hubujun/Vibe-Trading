"""crypto REVERSAL/VOLUME: volume-weighted intraday reversal pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversal",
    "nickname": "量价反转压力",
    "theme": ["reversal", "volume"],
    "formula_latex": "-\\mathrm{ts\\_mean}\\left(\\left(\\frac{C-L}{H-L}-0.5\\right)\\frac{V}{\\mathrm{ts\\_mean}(V,20)},5\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative of volume-weighted close location within daily range; high-volume closes near highs signal overextension.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative volume-weighted intraday reversal pressure."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    pos = safe_div(close - low, high - low)
    rel_vol = safe_div(volume, ts_mean(volume, 20))
    pressure = (pos - 0.5) * rel_vol
    return -ts_mean(pressure, 5)