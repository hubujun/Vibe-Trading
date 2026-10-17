"""crypto VOLUME: short-horizon signed volume-pressure acceleration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure_accel",
    "nickname": "量压加速度",
    "theme": ["volume"],
    "formula_latex": (
        "\\mathrm{imb}(n)_t = \\frac{\\frac{1}{n}\\sum_{i=0}^{n-1}"
        " \\mathrm{sgn}(r_{t-i})\\,V_{t-i}}{\\frac{1}{n}\\sum_{i=0}^{n-1} V_{t-i}}"
        ",\\quad f_t = \\mathrm{imb}(5)_t - \\mathrm{imb}(20)_t"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": (
        "Signed-volume (OBV-style) imbalance over 5 bars minus the same imbalance "
        "over 20 bars. Positive when fresh buying pressure exceeds the coin's own "
        "established flow balance, negative when fresh distribution dominates."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the acceleration of signed volume pressure, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    signed_volume = np.sign(ret1) * volume

    pressure_fast = safe_div(ts_mean(signed_volume, 5), ts_mean(volume, 5))
    pressure_slow = safe_div(ts_mean(signed_volume, 20), ts_mean(volume, 20))

    factor = pressure_fast - pressure_slow
    return factor.replace([np.inf, -np.inf], np.nan)