"""crypto VOLATILITY: recent range expansion reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_compression_reversal",
    "nickname": "波动区间反转",
    "theme": ["volatility", "reversal"],
    "formula_latex": (
        "\\mathrm{rank}\\left("
        "-\\overline{\\left(\\frac{\\overline{\\mathrm{range}}_5}"
        "{\\overline{\\mathrm{range}}_{30}}\\right)}_3\\right),\\quad "
        "\\mathrm{range}=\\frac{H-L}{C}"
    ),
    "columns_required": ["high", "low", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 35,
    "notes": (
        "Ratio of short-term to long-term relative high-low range, smoothed "
        "over 3 bars and negated. Recent range expansion tends to mean-revert."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of range-expansion reversal signal."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)

    rng = safe_div(high - low, close)
    short_range = ts_mean(rng, 5)
    long_range = ts_mean(rng, 30)
    ratio = safe_div(short_range, long_range)
    smoothed = ts_mean(ratio, 3)
    return rank(-smoothed)