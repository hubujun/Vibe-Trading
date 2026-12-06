"""crypto VOLUME: net volume pressure over a rolling window."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure",
    "nickname": "Volume Pressure",
    "theme": ["volume"],
    "formula_latex": r"\frac{\sum_{i=0}^{n-1} V_{t-i} \cdot \mathrm{sign}(R_{t-i})}{\sum_{i=0}^{n-1} V_{t-i}}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Rolling net signed volume divided by total volume, where sign is the daily return sign.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the net volume pressure factor."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    signed_vol = np.sign(ret) * volume
    pressure = safe_div(ts_mean(signed_vol, 20), ts_mean(volume, 20))
    return pressure