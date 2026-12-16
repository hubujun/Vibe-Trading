"""crypto VOLUME: volume-confirmed range expansion factor."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_regime",
    "nickname": "量能波动扩张",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{decay}_3\\left(\\frac{V_t}{\\mathrm{MA}_{20}(V)_t} \\cdot \\frac{(H_t-L_t)/C_t}{\\mathrm{MA}_{20}((H-L)/C)_t}\\right)\\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 20,
    "notes": "Relative volume combined with relative intraday range expansion, linearly decayed over 3 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-confirmed range expansion aligned to the close panel."""
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    rel_range = safe_div(high - low, close)
    rel_vol = safe_div(volume, ts_mean(volume, 20))
    range_base = ts_mean(rel_range, 20)
    expansion = safe_div(rel_range, range_base)
    raw = rel_vol * expansion
    smoothed = decay_linear(raw, 3)
    return rank(smoothed)