"""crypto VOLUME: volume-price co-movement reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_reversal",
    "nickname": "量价协动反转",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{corr}_{20}(\\Delta C_t,\\Delta V_t)\\cdot\\mathrm{ts\\_rank}_{20}(V_t)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Short-horizon price-volume change correlation weighted by rolling volume rank, with a reversal sign.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negative volume-price co-movement correlation aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    price_change = delta(close, 1)
    volume_change = delta(volume, 1)
    correlation = ts_corr(price_change, volume_change, 20)
    volume_rank = ts_rank(volume, 20)
    return -correlation * volume_rank