"""crypto VOLUME: volume-price range rank divergence."""

from __future__ import annotations

import pandas as pd

from src.factors.base import ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_rank_divergence",
    "nickname": "量价区间分歧",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}_{20}(V_t) - \\mathrm{rank}_{20}(P_t)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Cross-checks where volume and close sit inside their own 20-bar ranges.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the difference between rolling volume rank and rolling close rank."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    return ts_rank(volume, 20) - ts_rank(close, 20)