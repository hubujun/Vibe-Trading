"""crypto VOLUME: volume-range coupling regime."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_corr, ts_rank, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_coupling",
    "nickname": "量价波幅耦合",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{zscore}\\left(\\mathrm{decay}\\left(\\mathrm{corr}_{10}\\left(V_t,\\frac{H_t-L_t}{C_t}\\right)\\cdot\\left(\\mathrm{rank}_{20}(V_t)-0.5\\right),5\\right)\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Measures whether abnormal volume is coupled with intraday range expansion, then decayed and z-scored cross-sectionally.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-range coupling factor aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex(
        index=close.index, columns=close.columns
    )
    low = panel["low"].astype(float).reindex(
        index=close.index, columns=close.columns
    )
    volume = panel["volume"].astype(float).reindex(
        index=close.index, columns=close.columns
    )

    range_pct = safe_div(high - low, close)
    vol_rank = ts_rank(volume, 20)
    coupling = ts_corr(volume, range_pct, 10) * (vol_rank - 0.5)
    result = zscore(decay_linear(coupling, 5))
    return result.replace([np.inf, -np.inf], np.nan)