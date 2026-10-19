"""crypto REVERSAL: volume-weighted close location reversal."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_range_reversal",
    "nickname": "量权区间反转",
    "theme": ["reversal", "volume"],
    "formula_latex": "-\\mathrm{zscore}\\left(\\mathrm{ts\\_mean}\\left(\\frac{C_t-(H_t+L_t)/2}{H_t-L_t},5\\right)\\right)\\cdot\\mathrm{rank}(V_t)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 5,
    "notes": "Short-horizon reversal of close position inside the daily range, amplified by cross-sectional volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    mid = (high + low) / 2.0
    close_pos = safe_div(close - mid, high - low)
    smoothed = ts_mean(close_pos, 5)
    return -zscore(smoothed) * rank(volume)