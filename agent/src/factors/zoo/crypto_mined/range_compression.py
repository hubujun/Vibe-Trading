"""crypto VOLATILITY: range compression preceded by volume surge breakout setup."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_rank, decay_linear

__alpha_meta__ = {
    "id": "crypto_mined_range_compression",
    "nickname": "波动压缩突破",
    "theme": ["volatility"],
    "formula_latex": "\\left(1-\\frac{\\mathrm{ts\\_mean}((H-L)/C,5)}{\\mathrm{ts\\_mean}((H-L)/C,20)}\\right)\\cdot\\mathrm{ts\\_rank}(V,20)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 25,
    "notes": "Relative compression of short-term range against long-term range interacted with rolling volume rank. Positive values flag tightly coiled price action with rising volume, a classic breakout setup.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the smoothed range-compression breakout setup signal."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    rng = safe_div(high - low, close)
    rng_short = ts_mean(rng, 5)
    rng_long = ts_mean(rng, 20)
    comp_ratio = safe_div(rng_short, rng_long)
    compression = 1.0 - comp_ratio

    vol_rank = ts_rank(volume, 20)
    setup = compression * vol_rank
    return decay_linear(setup, 3)