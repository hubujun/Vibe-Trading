from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto volatility: volume-weighted volatility-of-volatility skew."""


import numpy as np
import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_vol_of_vol_volume_skew",
    "nickname": "Volume-Weighted Vol-of-Vol Skew",
    "theme": ["volatility"],
    "formula_latex": r"-\mathrm{rank}\big(\mathrm{zscore}(\log(\mathrm{ts\_std}(R,5)/\mathrm{ts\_std}(R,20))) \cdot \mathrm{rank}(\mathrm{ts\_mean}(V,5)/\mathrm{ts\_mean}(V,20))\big)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": (
        "Cross-sectional interaction of short-vs-long realized volatility ratio "
        "and short-vs-long volume ratio. High values indicate expanding short-term "
        "volatility accompanied by volume surge (crowded/euphoric); we short these "
        "and long names where short vol collapsed while volume dried up."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-weighted vol-of-vol skew factor."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))

    vol_short = ts_std(ret, 5)
    vol_long = ts_std(ret, 20)
    vol_ratio = safe_div(vol_short, vol_long)
    vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)

    vol_ratio_z = zscore(vol_ratio)

    vol_short_mean = ts_mean(volume, 5)
    vol_long_mean = ts_mean(volume, 20)
    vratio = safe_div(vol_short_mean, vol_long_mean)
    vratio = vratio.replace([np.inf, -np.inf], np.nan)

    interaction = vol_ratio_z * rank(vratio)

    factor = -rank(interaction)
    return factor