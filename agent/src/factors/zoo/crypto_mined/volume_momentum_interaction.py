"""crypto VOLUME: volume z-score times price momentum rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, ts_rank, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_momentum_interaction",
    "nickname": "量价动量交互",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{zscore}(V_t) \\cdot \\mathrm{ts\\_rank}(\\Delta C_t, 10)\\right)",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 11,
    "notes": "Cross-sectional volume z-score multiplied by 10-bar time-series rank of price change, then ranked.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of volume z-score times price momentum rank."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    vol_z = zscore(volume)
    mom_rank = ts_rank(delta(close, 1), 10)
    interaction = vol_z * mom_rank
    return rank(interaction)