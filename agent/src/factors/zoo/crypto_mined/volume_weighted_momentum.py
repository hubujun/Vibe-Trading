"""crypto MOMENTUM/VOLUME: volume-ranks weighted 5-bar return."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_momentum",
    "nickname": "成交量加权动量",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\frac{C_t-C_{t-5}}{C_{t-5}}\\right)\\cdot\\mathrm{ts\\_rank}(V,20)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "5-bar return cross-sectional rank multiplied by 20-bar volume time-series rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 5-bar return rank multiplied by 20-bar volume rank."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex_like(close)

    ret_5 = safe_div(delta(close, 5), close.shift(5))
    ret_rank = rank(ret_5)
    volume_rank = ts_rank(volume, 20)
    return ret_rank * volume_rank