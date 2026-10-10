"""crypto MICROSTRUCTURE: volume-weighted intraday close-location pressure, faded."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_vol_pressure_reversal",
    "nickname": "量压反转因子",
    "theme": ["microstructure", "reversal"],
    "formula_latex": (
        "-\\mathrm{decay}_5\\!\\left(\\left(\\frac{C-L}{H-L}-0.5\\right)"
        "\\cdot z\\!\\left(\\overline{V}_5\\right)\\right)"
    ),
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 10,
    "notes": (
        "Bar close location inside the high-low range, scaled by the "
        "cross-sectional z-score of 5-day average volume, then linearly "
        "decayed and sign-flipped: extreme volume-backed buying pressure "
        "near the bar high is faded over the following days."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negated, decayed volume-weighted close-location pressure."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    bar_range = high - low
    location = safe_div(close - low, bar_range)
    rel_vol = zscore(ts_mean(volume, 5))
    pressure = (location - 0.5) * rel_vol
    return -decay_linear(pressure, 5)