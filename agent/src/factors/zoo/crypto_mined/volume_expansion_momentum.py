"""crypto VOLUME: volume expansion weighted by price momentum."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_expansion_momentum",
    "nickname": "放量动量",
    "theme": ["volume"],
    "formula_latex": "\\left(\\frac{\\mathrm{mean}_5(\\mathrm{Volume})}{\\mathrm{mean}_{20}(\\mathrm{Volume})}-1\\right) \\cdot \\frac{\\mathrm{Close}_t-\\mathrm{Close}_{t-10}}{\\mathrm{Close}_{t-10}}",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 32,
    "notes": "Short-term volume expansion multiplied by 10-bar price momentum.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume expansion weighted by price momentum."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    short_volume = ts_mean(volume, 5)
    long_volume = ts_mean(volume, 20)
    volume_expansion = safe_div(short_volume, long_volume) - 1.0

    price_momentum = safe_div(delta(close, 10), close.shift(10))
    return volume_expansion * price_momentum