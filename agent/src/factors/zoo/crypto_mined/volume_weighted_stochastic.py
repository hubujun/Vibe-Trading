"""crypto MOMENTUM: volume-weighted stochastic oscillator."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_max, ts_mean, ts_min

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_stochastic",
    "nickname": "量权随机指标",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\frac{\\mathrm{Close} - \\min_{14}(\\mathrm{Low})}{\\max_{14}(\\mathrm{High}) - \\min_{14}(\\mathrm{Low})} \\cdot \\frac{\\mathrm{Volume}}{\\mathrm{ts\\_mean}(\\mathrm{Volume}, 14)}",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 14,
    "min_warmup_bars": 14,
    "notes": "14-day stochastic oscillator multiplied by volume relative to its 14-day mean.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-weighted stochastic oscillator aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex(index=close.index, method="ffill")
    low = panel["low"].astype(float).reindex(index=close.index, method="ffill")
    volume = panel["volume"].astype(float).reindex(index=close.index, method="ffill")

    min_low = ts_min(low, 14)
    max_high = ts_max(high, 14)
    stoch = safe_div(close - min_low, max_high - min_low)
    vol_ratio = safe_div(volume, ts_mean(volume, 14))
    return stoch * vol_ratio