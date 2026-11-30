"""crypto VOLUME: volume-price divergence reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_divergence",
    "nickname": "量价背离反转",
    "theme": ["volume"],
    "formula_latex": r"-(\mathrm{rank}(\mathrm{ts\_corr}(\Delta close, \Delta volume, 10)) - 0.5) \times \mathrm{ts\_rank}(volume, 20)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 20,
    "notes": "Reversal signal when recent price and volume changes are negatively correlated, weighted by volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    price_chg = delta(close, 1)
    volume_chg = delta(volume, 1)
    corr = ts_corr(price_chg, volume_chg, 10)
    corr_rank = rank(corr) - 0.5
    vol_rank = ts_rank(volume, 20)
    return -corr_rank * vol_rank