"""crypto VOLUME: rolling return-volume divergence."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_divergence",
    "nickname": "Volume Return Divergence",
    "theme": ["volume"],
    "formula_latex": r"-\operatorname{ts\_corr}\left(\frac{\Delta Close_t}{Close_{t-1}},\frac{\Delta Volume_t}{\operatorname{ts\_mean}(Volume,20)},10\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 31,
    "notes": "Negative 10-bar correlation between returns and normalized volume changes; highlights volume-price divergence.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative rolling correlation of returns and volume changes."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret_1d = safe_div(delta(close, 1), close.shift(1))
    vol_base = ts_mean(volume, 20)
    vol_change = safe_div(delta(volume, 1), vol_base)
    corr = ts_corr(ret_1d, vol_change, 10)

    return -corr