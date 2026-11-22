"""crypto REVERSAL: intraday return amplified by volume surge."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_intraday_volume_reversal",
    "nickname": "日内放量反转",
    "theme": ["reversal", "volume"],
    "formula_latex": r"-zscore\left( \frac{close-open}{open} \cdot \frac{volume}{ts\_mean(volume,10)} \right)",
    "columns_required": ["close", "open", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 10,
    "notes": "Negative cross-sectional z-score of intraday return amplified by volume surge; high-volume up moves are faded.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negative volume-amplified intraday reversal signal."""
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    volume = panel["volume"].astype(float)

    intraday_ret = safe_div(close - open_, open_)
    volume_base = ts_mean(volume, 10)
    volume_surge = safe_div(volume, volume_base)
    raw = intraday_ret * volume_surge
    return -zscore(raw)