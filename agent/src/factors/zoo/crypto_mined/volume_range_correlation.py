"""crypto VOLUME: rolling correlation between volume and intraday range."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_corr

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_correlation",
    "nickname": "量幅相关性",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{ts\_corr}\left(\mathrm{volume},\,\frac{\mathrm{high}-\mathrm{low}}{\mathrm{close}};\,10\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 11,
    "notes": "Rolling correlation of volume with relative intraday range.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return rolling volume/range correlation aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)
    rel_range = safe_div(high - low, close)
    return ts_corr(volume, rel_range, 10)