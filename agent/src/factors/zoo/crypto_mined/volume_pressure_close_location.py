"""crypto VOLUME: volume-weighted close location pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure_close_location",
    "nickname": "Volume-pressure close location",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\frac{2C_t-H_t-L_t}{H_t-L_t}\\cdot(\\mathrm{ts\\_rank}(V_t/\\bar{V}_{20},20)-0.5),5\\right)\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Close location inside the high-low range, weighted by relative volume intensity and smoothed.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-weighted close-location pressure score."""
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    clv = safe_div(2.0 * close - high - low, high - low)
    rel_volume = safe_div(volume, ts_mean(volume, 20))
    volume_rank = ts_rank(rel_volume, 20)
    raw = ts_mean(clv * (volume_rank - 0.5), 5)
    return rank(raw)