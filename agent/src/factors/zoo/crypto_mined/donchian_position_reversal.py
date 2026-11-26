"""crypto REVERSAL: Donchian close-position reversal."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_max, ts_min

__alpha_meta__ = {
    "id": "crypto_mined_donchian_position_reversal",
    "nickname": "通道位置反转",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\mathrm{rank}\\left(\\frac{\\mathrm{close}-\\min_{20}(\\mathrm{low})}{\\max_{20}(\\mathrm{high})-\\min_{20}(\\mathrm{low})}\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 20,
    "notes": "Negative cross-sectional rank of close position inside a 20-bar high-low channel, capturing short-term overbought reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    upper = ts_max(high, 20)
    lower = ts_min(low, 20)
    channel_pos = safe_div(close - lower, upper - lower)
    return -rank(channel_pos)