"""crypto MOMENTUM: volume-confirmed 20-bar return momentum."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_momentum",
    "nickname": "量能确认动量",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\mathrm{ts\\_rank}_{10}\\left(\\mathrm{ts\\_rank}_{20}(r_{20})\\cdot(1+\\mathrm{ts\\_rank}_{20}(v_t/\\bar{v}_{20}-1))\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 50,
    "notes": "20-bar price momentum confirmed by relative volume acceleration, then time-series ranked.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-confirmed momentum rank aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret_20 = safe_div(close - close.shift(20), close.shift(20))
    vol_accel = safe_div(volume, ts_mean(volume, 20)) - 1.0
    mom_rank = ts_rank(ret_20, 20)
    vol_rank = ts_rank(vol_accel, 20)
    return ts_rank(mom_rank * (1.0 + vol_rank), 10)