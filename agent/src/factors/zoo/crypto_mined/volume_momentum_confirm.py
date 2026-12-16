"""crypto VOLUME: volume-confirmed price momentum signal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_momentum_confirm",
    "nickname": "量价动量确认",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{mean}_{5}\left( \mathrm{sign}(\Delta C_t) \cdot \frac{V_t}{\mathrm{mean}_{20}(V_t)} \cdot \frac{\Delta C_t}{C_{t-1}} \right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Volume-confirmed price momentum: signed abnormal volume times return, smoothed over 5 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex_like(close)

    price_change = delta(close, 1)
    ret = safe_div(price_change, close.shift(1))
    vol_mean = ts_mean(volume, 20)
    abnormal_volume = safe_div(volume, vol_mean)
    signed_volume = np.sign(price_change) * abnormal_volume
    raw_signal = signed_volume * ret
    signal = ts_mean(raw_signal, 5)
    return signal