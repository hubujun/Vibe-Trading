"""crypto VOLUME: rolling correlation between volume changes and returns.

Captures whether trading activity confirms the direction of price moves. A
high (low) correlation means volume expands on up moves (down moves), i.e.
volume-backed trend participation; a negative correlation flags
volume-price divergence typical of exhaustion.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr",
    "nickname": "量价相关背离",
    "theme": ["volume"],
    "formula_latex": (
        "\\mathrm{zscore}\\left("
        "\\mathrm{corr}_{20}\\left("
        "\\frac{\\Delta V_t}{V_{t-1}},\\;"
        "\\frac{\\Delta C_t}{C_{t-1}}\\right)\\right)"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 22,
    "notes": (
        "20-bar rolling Pearson correlation between relative volume change "
        "and simple return, then cross-sectionally z-scored. Positive values "
        "indicate volume-confirmed directional flow; negative values indicate "
        "volume expanding against the price move."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the cross-sectional z-score of volume-return correlation."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    vol_chg = safe_div(delta(volume, 1), volume.shift(1))

    corr = ts_corr(vol_chg, ret, 20)
    return zscore(corr)