"""crypto REVERSAL: volume-weighted intraday gap reversal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_gap_reversal",
    "nickname": "量价缺口反转",
    "theme": ["reversal"],
    "formula_latex": r"-\mathrm{ts\_mean}\left(\frac{C_t-O_t}{O_t}\cdot\frac{V_t}{\mathrm{ts\_mean}(V,10)},3\right)",
    "columns_required": ["close", "open", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 12,
    "notes": "Negative volume-weighted close-to-open return over three bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-weighted gap reversal factor aligned to close."""
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float).reindex(index=close.index, columns=close.columns)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    intraday_return = safe_div(close - open_, open_)
    relative_volume = safe_div(volume, ts_mean(volume, 10))
    factor = -ts_mean(intraday_return * relative_volume, 3)
    return factor.replace([np.inf, -np.inf], np.nan)