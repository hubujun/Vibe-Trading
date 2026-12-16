"""crypto REVERSAL/VOLUME: close-location-value volume-weighted reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_clv_volume_reversal",
    "nickname": "CLV成交量反转",
    "theme": ["reversal", "volume", "microstructure"],
    "formula_latex": "(\\mathrm{Rank}(-\\mathrm{CLV}_{5})-0.5)(0.5+\\mathrm{TSRank}_{20}(\\mathrm{Volume}))",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Reversal of average close location value, amplified by recent volume percentile.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """CLV reversal score aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    clv = safe_div((close - low) - (high - close), high - low)
    clv_rev = -ts_mean(clv, 5)
    vol_rank = ts_rank(volume, 20)

    return (rank(clv_rev) - 0.5) * (0.5 + vol_rank)