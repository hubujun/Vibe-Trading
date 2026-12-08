"""crypto VOLUME: relative-volume weighted range compression."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_relative_volume_range_compression",
    "nickname": "相对量能区间压缩",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\frac{H_t-L_t}{C_t}\\cdot\\frac{V_t}{\\mathrm{ts\\_mean}(V_t,20)},10\\right)\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 30,
    "notes": "Negative cross-sectional rank of relative-volume weighted high-low range over ten bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-weighted range compression signal."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    bar_range = safe_div(high - low, close)
    rel_volume = safe_div(volume, ts_mean(volume, 20))
    weighted_range = bar_range * rel_volume
    return -rank(ts_mean(weighted_range, 10))