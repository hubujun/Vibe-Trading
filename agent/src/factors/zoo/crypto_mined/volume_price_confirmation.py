"""crypto VOLUME: rolling correlation between returns and relative volume surprise."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_confirmation",
    "nickname": "量价确认度",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{corr}_{20}\\left(\\frac{C_t - C_{t-1}}{C_{t-1}},\\; \\frac{V_t}{\\overline{V}^{(20)}_t} - 1\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 45,
    "notes": (
        "Rolling 20-bar correlation between the daily return and the relative "
        "volume surprise V_t/mean(V,20)-1. Positive readings mean up/down moves "
        "are being confirmed by volume expansion (persistent trend); negative "
        "readings flag moves on shrinking volume (fragile, prone to fade)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the rolling return/volume-surprise correlation, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    vol_base = ts_mean(volume, 20)
    vol_surprise = safe_div(volume, vol_base) - 1.0

    return ts_corr(ret, vol_surprise, 20)