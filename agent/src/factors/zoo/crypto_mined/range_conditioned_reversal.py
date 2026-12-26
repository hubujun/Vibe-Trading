"""crypto REVERSAL: range-conditioned short-term reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import (
    safe_div,
    ts_rank,
    zscore,
)

__alpha_meta__ = {
    "id": "crypto_mined_range_conditioned_reversal",
    "nickname": "振幅条件反转",
    "theme": ["reversal", "volatility"],
    "formula_latex": "\\mathrm{zscore}\\left(\\left(0.5-\\mathrm{ts\\_rank}_5(C)\\right)\\cdot \\mathrm{ts\\_rank}_{20}\\left(\\frac{H-L}{C}\\right)\\right)",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Short-term reversal amplified when recent intraday range is elevated.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex(index=close.index, columns=close.columns)
    low = panel["low"].astype(float).reindex(index=close.index, columns=close.columns)

    rev = 0.5 - ts_rank(close, 5)
    range_ratio = safe_div(high - low, close)
    vol_rank = ts_rank(range_ratio, 20)
    signal = zscore(rev * vol_rank)
    return signal