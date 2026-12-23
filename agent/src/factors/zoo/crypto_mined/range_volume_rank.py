"""crypto VOLATILITY/VOLUME: intraday range and volume rank interaction."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_range_volume_rank",
    "nickname": "区间波动成交量共振",
    "theme": ["volatility", "volume"],
    "formula_latex": "\\mathrm{ts\\_rank}\\left(\\frac{H-L}{C},20\\right)\\cdot\\mathrm{ts\\_rank}(V,20)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Rank of intraday range relative to close multiplied by rank of volume over 20 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the product of 20-bar range rank and 20-bar volume rank."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex_like(close)
    low = panel["low"].astype(float).reindex_like(close)
    volume = panel["volume"].astype(float).reindex_like(close)

    range_ratio = safe_div(high - low, close)
    range_rank = ts_rank(range_ratio, 20)
    volume_rank = ts_rank(volume, 20)
    return range_rank * volume_rank