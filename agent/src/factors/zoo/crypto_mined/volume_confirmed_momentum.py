"""crypto VOLUME: volume-confirmed short-horizon momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import (
    decay_linear,
    delta,
    safe_div,
    signed_power,
    ts_rank,
    zscore,
)

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_momentum",
    "nickname": "量能确认动量",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{zscore}\\left(\\mathrm{decay}\\left(\\mathrm{signed\\_power}\\left(\\frac{C_t-C_{t-3}}{C_{t-3}},0.5\\right)\\cdot\\left(\\mathrm{rank}_{20}(V_t)-0.5\\right),5\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 22,
    "notes": "Three-day signed return compressed by signed power and weighted by abnormal volume rank, then decayed and cross-sectionally z-scored.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-confirmed short-horizon momentum aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(
        index=close.index, columns=close.columns
    )

    ret3 = safe_div(delta(close, 3), close.shift(3))
    vol_rank = ts_rank(volume, 20)
    vol_weight = vol_rank - 0.5
    raw = signed_power(ret3, 0.5) * vol_weight
    result = zscore(decay_linear(raw, 5))
    return result.replace([np.inf, -np.inf], np.nan)