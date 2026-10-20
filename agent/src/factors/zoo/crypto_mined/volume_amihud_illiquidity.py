"""crypto VOLUME: Amihud-style volume illiquidity."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_amihud_illiquidity",
    "nickname": "Amihud Volume Illiquidity",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{rank}\left(-\mathrm{ts\_mean}\left(\frac{|C/O-1|}{C\cdot V},10\right)\right)",
    "columns_required": ["close", "open", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 10,
    "notes": "Negative rolling Amihud illiquidity: high values indicate better liquidity per unit of volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(close - open_, open_)
    dollar_volume = close * volume
    illiq = safe_div(ret.abs(), dollar_volume)
    smoothed = ts_mean(illiq, 10)
    return rank(-smoothed)