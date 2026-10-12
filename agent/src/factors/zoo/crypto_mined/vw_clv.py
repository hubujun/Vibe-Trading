"""crypto VOLUME/MOMENTUM: volume-weighted close location value."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_vw_clv",
    "nickname": "量价位置",
    "theme": ["volume", "momentum"],
    "formula_latex": "\\mathrm{decay}_5\\left(\\mathrm{ts\\_mean}_{14}\\left(\\frac{C_t-L_t}{H_t-L_t} \\cdot \\frac{V_t}{\\mathrm{ts\\_mean}_{14}(V_t)}\\right)-0.5\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 35,
    "notes": "Volume-weighted average of close location within the daily range, centered at zero.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    clv = safe_div(close - low, high - low)
    vol_rel = safe_div(volume, ts_mean(volume, 14))
    weighted_clv = clv * vol_rel
    return decay_linear(ts_mean(weighted_clv, 14) - 0.5, 5)