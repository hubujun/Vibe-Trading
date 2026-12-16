"""crypto VOLUME: volume-backed intraday range pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_pressure",
    "nickname": "量能振幅压力",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{mean}_{5}\left( \frac{V_t}{\mathrm{mean}_{20}(V_t)} \cdot \frac{H_t - L_t}{C_t} \right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Abnormal volume multiplied by intraday range as a fraction of close, smoothed over 5 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex_like(close)
    low = panel["low"].astype(float).reindex_like(close)
    volume = panel["volume"].astype(float).reindex_like(close)

    vol_mean = ts_mean(volume, 20)
    abnormal_volume = safe_div(volume, vol_mean)
    intraday_range = safe_div(high - low, close)
    raw_pressure = abnormal_volume * intraday_range
    signal = ts_mean(raw_pressure, 5)
    return signal