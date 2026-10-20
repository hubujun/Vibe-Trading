"""crypto VOLUME: volume-confirmed intraday range pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, decay_linear

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_pressure",
    "nickname": "量价区间压力",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{decay}_5\\left(\\frac{V_t}{\\mathrm{MA}_{20}(V)_t}\\cdot\\frac{2C_t-H_t-L_t}{H_t-L_t}\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Volume-scaled close location within the daily high-low range; positive when volume expands alongside closes near the high.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    volume_ratio = safe_div(volume, ts_mean(volume, 20))
    range_location = safe_div(2.0 * close - high - low, high - low)
    raw = volume_ratio * range_location
    return decay_linear(raw, 5)