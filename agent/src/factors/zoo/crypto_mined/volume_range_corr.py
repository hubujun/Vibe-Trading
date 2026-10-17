"""crypto VOLUME: volume-range correlation scaled by volume rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_corr",
    "nickname": "量幅相关性",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{ts\_corr}(volume, \frac{high - low}{close}, 10) \cdot \mathrm{ts\_rank}(volume, 20)",
    "columns_required": ["volume", "high", "low", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Rolling correlation between volume and intraday range, scaled by volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-range correlation times volume rank."""
    volume = panel["volume"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    range_pct = safe_div(high - low, close)
    corr = ts_corr(volume, range_pct, 10)
    vol_rank = ts_rank(volume, 20)
    return corr * vol_rank