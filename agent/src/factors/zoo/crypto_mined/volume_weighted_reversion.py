"""crypto VOLUME: volume-weighted price reversion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversion",
    "nickname": "量价偏离回归",
    "theme": ["volume"],
    "formula_latex": (
        "\\bar{P}^{V}_{20} = \\frac{\\sum_{20} P^{typ}_t V_t}{\\sum_{20} V_t}"
        ",\\quad d_t = \\frac{C_t - \\bar{P}^{V}_{20}}{\\bar{P}^{V}_{20}}"
        ",\\quad f_t = -d_t\\cdot "
        "\\mathrm{ts\\_rank}_{60}\\!\\left(\\frac{\\mathrm{MA}_5(V)}{\\mathrm{MA}_{20}(V)}\\right)"
    ),
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 80,
    "notes": (
        "Deviation of close from the 20-bar volume-weighted typical price, scaled "
        "by the ranked short/long volume ratio. Price stretched above the "
        "volume-weighted anchor while volume expands is expected to revert down."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-weighted price-deviation reversion signal."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    typical = (high + low + close) / 3.0
    vw_price = safe_div(ts_mean(typical * volume, 20), ts_mean(volume, 20))
    deviation = safe_div(close - vw_price, vw_price)

    vol_ratio = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    expansion = ts_rank(vol_ratio, 60)

    factor = -deviation * expansion
    return factor.replace([np.inf, -np.inf], np.nan)