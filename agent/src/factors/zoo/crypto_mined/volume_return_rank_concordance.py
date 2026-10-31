"""crypto VOLUME: rolling concordance of return ranks and volume ranks."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_rank_concordance",
    "nickname": "Volume-Return Rank Concordance",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{Corr}_{20}\left(\mathrm{Rank}_{20}(\Delta C_t),\,\mathrm{Rank}_{20}(V_t)\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 40,
    "notes": "20-bar rolling correlation between rolling ranks of daily return and volume; captures volume confirmation of price moves.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)
    ret_rank = ts_rank(delta(close, 1), 20)
    vol_rank = ts_rank(volume, 20)
    return ts_corr(ret_rank, vol_rank, 20)