"""crypto VOLUME: short-term volume burst z-score."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_volume_burst_zscore",
    "nickname": "成交量脉冲Z分数",
    "theme": ["volume"],
    "formula_latex": "\\frac{\\mathrm{mean}_5(V_t) - \\mathrm{mean}_{20}(V_t)}{\\mathrm{std}_{20}(V_t)}",
    "columns_required": ["volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Normalized excess of short-term average volume over longer-term average volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume burst z-score aligned to close."""
    close = panel["close"]
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    short_vol = ts_mean(volume, 5)
    long_vol = ts_mean(volume, 20)
    vol_std = ts_std(volume, 20)
    return safe_div(short_vol - long_vol, vol_std)