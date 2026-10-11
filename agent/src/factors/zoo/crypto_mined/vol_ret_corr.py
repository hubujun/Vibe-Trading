"""crypto VOLUME: rolling correlation between returns and volume changes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, safe_div, ts_corr

__alpha_meta__ = {
    "id": "crypto_mined_vol_ret_corr",
    "nickname": "量价相关趋势",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{corr}_{20}\\!\\left(r_t,\\, \\Delta \\log V_t\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 22,
    "notes": (
        "Rolling 20-day Pearson correlation between daily simple returns and "
        "day-over-day log-volume changes. High positive values indicate "
        "up-moves are being confirmed by volume expansion; low/negative values "
        "flag volume-price divergence."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the 20-day return/volume-change correlation per instrument."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(close, close.shift(1)) - 1.0

    # Guard against zero/negative volume so log() yields NaN rather than -inf.
    log_vol = np.log(volume.where(volume > 0.0))
    vol_chg = delta(log_vol, 1)

    return ts_corr(ret, vol_chg, 20)