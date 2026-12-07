"""crypto VOLUME: volume-price correlation trend."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_trend",
    "nickname": "量价相关性趋势",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{ts\_rank}\left(\mathrm{ts\_corr}(\Delta C_t, \Delta V_t, 20), 60\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 20,
    "min_warmup_bars": 80,
    "notes": "Rolling correlation between price changes and volume changes, ranked over time as a trend confirmation signal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-price correlation trend signal aligned to close index."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    price_change = delta(close, 1)
    volume_change = delta(volume, 1)
    corr = ts_corr(price_change, volume_change, 20)
    return ts_rank(corr, 60)