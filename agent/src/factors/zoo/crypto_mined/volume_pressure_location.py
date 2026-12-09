"""crypto VOLUME: volume-weighted close-location pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure_location",
    "nickname": "量价位置压力",
    "theme": ["volume"],
    "formula_latex": r"\operatorname{rank}_{cs}\left(\operatorname{decay\_linear}_{5}\left(\operatorname{CLV}_t \cdot \operatorname{rank}_{cs}\left(\frac{V_t}{\bar V_{20}}\right)\right)\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Close location within the daily high-low range, weighted by cross-sectional volume shock and smoothed with a linear decay.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-weighted close-location pressure."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    clv = safe_div((close - low) - (high - close), high - low)
    vol_shock = safe_div(volume, ts_mean(volume, 20))
    pressure = clv * rank(vol_shock)
    return rank(decay_linear(pressure, 5))