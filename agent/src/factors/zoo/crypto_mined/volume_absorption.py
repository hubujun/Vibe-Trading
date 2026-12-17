"""crypto VOLUME: volume absorption versus absolute price movement."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import decay_linear, delta, ts_rank, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_absorption",
    "nickname": "成交量吸收",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{zscore}\\left(\\mathrm{decay}\\left(\\mathrm{rank}_{20}(V_t)-\\mathrm{rank}_{20}(|\\Delta C_t|),5\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "High volume relative to recent history without a commensurate absolute price move indicates volume absorption.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-absorption score aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(
        index=close.index, columns=close.columns
    )

    vol_rank = ts_rank(volume, 20)
    abs_move_rank = ts_rank(delta(close, 1).abs(), 20)
    absorption = vol_rank - abs_move_rank
    result = zscore(decay_linear(absorption, 5))
    return result.replace([np.inf, -np.inf], np.nan)