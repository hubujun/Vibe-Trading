"""crypto VOLUME: price-volume correlation reversal factor."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_vol_price_corr_reversal",
    "nickname": "Volume Price Correlation Reversal",
    "theme": ["volume", "reversal"],
    "formula_latex": r"-\mathrm{decay}_{3}\left(\mathrm{tscorr}_{15}(close, volume)\left(\mathrm{tsrank}_{20}(close)-0.5\right)\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 20,
    "notes": "Reverses strong price-volume co-movement when close is near the top or bottom of its recent range.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return decayed negative price-volume correlation times range position."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    corr = ts_corr(close, volume, 15)
    price_rank = ts_rank(close, 20) - 0.5
    raw = -corr * price_rank
    return decay_linear(raw, 3)