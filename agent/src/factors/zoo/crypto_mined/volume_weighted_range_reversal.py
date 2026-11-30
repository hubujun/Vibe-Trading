"""crypto REVERSAL: volume-weighted intraday range reversal."""

import pandas as pd

from src.factors.base import safe_div, signed_power, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_range_reversal",
    "nickname": "量价日内反转",
    "theme": ["reversal", "volume"],
    "formula_latex": "-\\mathrm{TSMean}_{5}\\left(\\frac{Close-Open}{High-Low}\\sqrt{\\frac{Volume}{\\mathrm{TSMean}_{20}(Volume)}}\\right)",
    "columns_required": ["close", "open", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 24,
    "notes": "Intraday close-open position within the bar range, volume weighted, smoothed and negated for reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the smoothed negative volume-weighted intraday range position."""
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    bar_range = high - low
    intraday_pos = safe_div(close - open_, bar_range)
    vol_ratio = safe_div(volume, ts_mean(volume, 20))
    weighted = intraday_pos * signed_power(vol_ratio, 0.5)
    return -ts_mean(weighted, 5)