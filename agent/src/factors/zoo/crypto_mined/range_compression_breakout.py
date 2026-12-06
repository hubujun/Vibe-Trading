"""crypto VOLATILITY: range compression with channel position breakout bias."""

import pandas as pd

from src.factors.base import safe_div, ts_max, ts_mean, ts_min

__alpha_meta__ = {
    "id": "crypto_mined_range_compression_breakout",
    "nickname": "区间压缩突破",
    "theme": ["volatility", "momentum"],
    "formula_latex": "\\left(1-\\frac{\\mathrm{MA}_5(R)}{\\mathrm{MA}_{20}(R)}\\right)\\cdot \\frac{C_t-\\min_{20}(L)}{\\max_{20}(H)-\\min_{20}(L)},\\quad R_t=\\frac{H_t-L_t}{C_t}",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Range compression relative to long-term range, multiplied by position in the 20-bar high-low channel.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return range-compression breakout bias."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)

    rng = safe_div(high - low, close)
    short_rng = ts_mean(rng, 5)
    long_rng = ts_mean(rng, 20)
    compression = safe_div(short_rng, long_rng)

    low_20 = ts_min(low, 20)
    high_20 = ts_max(high, 20)
    channel_pos = safe_div(close - low_20, high_20 - low_20)
    return (1.0 - compression) * channel_pos