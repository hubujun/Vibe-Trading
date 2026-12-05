"""crypto REVERSAL: range position reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_min, ts_max

__alpha_meta__ = {
    "id": "crypto_mined_range_position_reversal",
    "nickname": "Range Position Reversal",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\frac{close - \\mathrm{ts\\_min}(low, 14)}{\\mathrm{ts\\_max}(high, 14) - \\mathrm{ts\\_min}(low, 14) + \\epsilon}",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 15,
    "notes": "Negative of close position within 14-day high-low range. When close is near the high, expect reversal down.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    min_low = ts_min(low, 14)
    max_high = ts_max(high, 14)
    range_val = max_high - min_low
    position = safe_div(close - min_low, range_val + 1e-12)
    factor = -1.0 * position
    return factor