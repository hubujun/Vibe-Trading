"""crypto REVERSAL: opening-gap absorption by the subsequent intraday move."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_gap_absorption_reversal",
    "nickname": "跳空吸收反转",
    "theme": ["reversal", "microstructure"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{TSMean}_5\\left(-\\frac{O_t-C_{t-1}}{C_{t-1}}\\cdot\\frac{C_t-O_t}{O_t}\\right)\\right)",
    "columns_required": ["open", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": "Measures whether the intraday move absorbs the opening gap; positive values indicate gap absorption and potential reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of recent gap-absorption scores."""
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    prev_close = close.shift(1)

    gap = safe_div(open_ - prev_close, prev_close)
    intraday_move = safe_div(close - open_, open_)
    absorption = -gap * intraday_move

    score = ts_mean(absorption, 5)
    return rank(score)