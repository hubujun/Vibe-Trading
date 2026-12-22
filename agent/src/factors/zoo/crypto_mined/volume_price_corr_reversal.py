"""crypto VOLUME: volume-price correlation reversal with volume rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import ts_corr, ts_rank, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_reversal",
    "nickname": "量价相关反转",
    "theme": ["volume"],
    "formula_latex": r"zscore\left( -ts\_corr_{10}(C,V) \cdot ts\_rank_{10}(V) \right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 10,
    "notes": "Negative 10-bar close-volume correlation scaled by the 10-bar volume rank, cross-sectionally z-scored.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    corr = ts_corr(close, volume, 10)
    vol_rank = ts_rank(volume, 10)
    raw = -corr * vol_rank
    return zscore(raw)