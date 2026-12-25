"""crypto VOLUME: volume shock reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_shock_reversal",
    "nickname": "放量反转",
    "theme": ["volume"],
    "formula_latex": "-\\operatorname{ts\\_rank}\\left(\\frac{V_t}{\\operatorname{ts\\_mean}(V,20)},20\\right) \\times \\frac{C_t-C_{t-5}}{C_{t-5}}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 40,
    "notes": "Negative interaction of relative volume rank and 5-bar price return, capturing volume-spike reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    vol_mean = ts_mean(volume, 20)
    vol_ratio = safe_div(volume, vol_mean)
    vol_rank = ts_rank(vol_ratio, 20)
    ret5 = safe_div(delta(close, 5), close.shift(5))
    return -vol_rank * ret5