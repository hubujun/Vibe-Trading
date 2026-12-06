"""crypto VOLUME: rolling correlation between volume and returns."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr",
    "nickname": "Volume-Price Correlation",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{Corr}(V_t, R_t, n)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 21,
    "notes": "Rolling Pearson correlation between volume and daily returns over 20 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the rolling volume-return correlation."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    corr = ts_corr(volume, ret, 20)
    return corr