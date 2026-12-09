"""crypto VOLUME: short- versus long-horizon volume rank acceleration."""

from __future__ import annotations

import pandas as pd

from src.factors.base import ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_rank_acceleration",
    "nickname": "Volume Rank Acceleration",
    "theme": ["volume"],
    "formula_latex": "ts\\_rank(Volume_t,5)-ts\\_rank(Volume_t,60)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 60,
    "notes": "Positive when current volume is unusually high relative to its short history versus its long history.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return short-horizon volume rank minus long-horizon volume rank."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex_like(close)

    return ts_rank(volume, 5) - ts_rank(volume, 60)