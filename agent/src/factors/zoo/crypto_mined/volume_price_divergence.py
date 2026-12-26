"""crypto VOLUME/REVERSAL: price-volume divergence weighted by volume rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import (
    decay_linear,
    delta,
    ts_corr,
    ts_rank,
)

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_divergence",
    "nickname": "量价背离",
    "theme": ["volume", "reversal"],
    "formula_latex": "-\\mathrm{decay}_5\\left(\\mathrm{corr}_{10}(\\Delta close,\\Delta volume)\\cdot\\mathrm{rank}_{20}(volume)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative rolling correlation between price and volume changes, scaled by volume rank; high values indicate volume-price divergence.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return decayed volume-price divergence factor aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    ret = delta(close, 1)
    vol_chg = delta(volume, 1)

    corr = ts_corr(ret, vol_chg, 10)
    vol_rank = ts_rank(volume, 20)

    combined = -corr * vol_rank
    return decay_linear(combined, 5)