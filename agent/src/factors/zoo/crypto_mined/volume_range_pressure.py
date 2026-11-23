"""crypto VOLUME: volume-range correlation pressure factor."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_pressure",
    "nickname": "Volume Range Pressure",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{ts\\_corr}(V,\\frac{H-L}{C},10)\\cdot\\left(\\mathrm{ts\\_rank}(V,20)-0.5\\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Measures whether volume expansion is associated with intraday range expansion.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume/range correlation weighted by relative volume rank."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    intraday_range = safe_div(high - low, close)
    range_volume_corr = ts_corr(volume, intraday_range, 10)
    volume_rank = ts_rank(volume, 20) - 0.5
    return range_volume_corr * volume_rank