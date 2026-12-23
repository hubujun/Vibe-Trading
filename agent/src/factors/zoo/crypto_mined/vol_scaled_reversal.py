"""crypto REVERSAL/VOLATILITY: volatility-scaled short-term reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_rank, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_vol_scaled_reversal",
    "nickname": "Vol Scaled Reversal",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\mathrm{ts\\_rank}(\\frac{\\Delta_{5} C}{\\sigma_{20}(C)},40)",
    "columns_required": ["close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 60,
    "notes": "Negative 5-bar return normalized by 20-bar volatility and ranked over 40 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)

    rev = -safe_div(delta(close, 5), ts_std(close, 20))
    return ts_rank(rev, 40)