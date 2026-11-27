"""crypto REVERSAL: range pressure reversion with volume confirmation."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_range_pressure_reversion",
    "nickname": "区间压力反转",
    "theme": ["reversal", "volume"],
    "formula_latex": "-\\mathrm{ts\\_rank}(\\mathrm{decay\\_linear}(\\mathrm{CLV},5),20) \\times \\mathrm{rank}(\\mathrm{VR})",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Short-term reversal using close location value inside the daily range, confirmed by volume ratio.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return range-pressure reversal weighted by cross-sectional volume ratio."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    clv = safe_div(2.0 * close - high - low, high - low)
    smooth_clv = decay_linear(clv, 5)
    pressure_rank = ts_rank(smooth_clv, 20)
    vol_ratio = safe_div(volume, ts_mean(volume, 20))
    vol_rank = rank(vol_ratio)
    return -pressure_rank * vol_rank