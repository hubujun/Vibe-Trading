"""crypto VOLUME: volume dry-up with price momentum breakout."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_dryup_breakout",
    "nickname": "Volume dry-up breakout",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(1-\\frac{\\overline{V}_{5}}{\\overline{V}_{30}}\\right)\\cdot\\mathrm{rank}\\left(\\frac{C_t}{\\overline{C}_{10}}-1\\right)",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 7,
    "min_warmup_bars": 30,
    "notes": "Low short-term volume relative to long-term volume, combined with positive 10-day price momentum, captures quiet accumulation and breakout potential.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    volume_short = ts_mean(volume, 5)
    volume_long = ts_mean(volume, 30)
    dryup = 1.0 - safe_div(volume_short, volume_long)
    momentum = safe_div(close, ts_mean(close, 10)) - 1.0

    return rank(dryup) * rank(momentum)