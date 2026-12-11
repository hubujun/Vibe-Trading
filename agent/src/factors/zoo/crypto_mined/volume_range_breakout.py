"""crypto VOLUME: volume-confirmed range breakout."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_max, ts_mean, ts_min

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_breakout",
    "nickname": "Volume Range Breakout",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{rank}\left(\frac{close_t-tsmin(low,20)}{tsmax(high,20)-tsmin(low,20)}\right)\cdot\mathrm{rank}\left(\frac{volume_t}{tsmean(volume,20)}\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 20,
    "notes": "Ranks closing location within a 20-bar high-low range and confirms it with relative volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-confirmed range-position breakout score."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    low20 = ts_min(low, 20)
    high20 = ts_max(high, 20)
    range_pos = safe_div(close - low20, high20 - low20)
    vol_ratio = safe_div(volume, ts_mean(volume, 20))

    return rank(range_pos) * rank(vol_ratio)