from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto alpha: volume-volatility regime divergence (VVRD).

Novel cross-sectional factor that combines the *dispersion* of volume
across time with the *dispersion* of returns, but crucially looks at the
RATIO between short-horizon and long-horizon coefficient of variation.
Coins where volume volatility is compressing while return volatility
is expanding (or vice versa) exhibit regime divergence that tends to
mean-revert cross-sectionally.

Signal construction:
  1. cv_vol  = ts_std(volume, 10) / ts_mean(volume, 10)     (short vol-of-volume)
  2. cv_ret  = ts_std(ret, 10)    / (|ts_mean(ret,10)| + eps) (short vol-of-ret)
  3. cv_vol_l, cv_ret_l  = same with 40-bar window
  4. divergence = (cv_vol - cv_vol_l) - (cv_ret - cv_ret_l)
     Positive => volume uncertainty rising faster than return uncertainty
     (potential accumulation/distribution); negative => price uncertainty
     expanding without volume confirmation (fragile move).
  5. Cross-sectional z-score, then negate so that "quiet volume + loud
     price" (fragile) coins are shorted and "loud volume + quiet price"
     (accumulation) are longed. Market-neutral by construction via
     cross-sectional z-score.

Uses only allowed imports.
"""


import numpy as np
import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_vol_vol_regime_divergence",
    "nickname": "量波-价波 背离",
    "theme": ["volatility", "volume"],
    "formula_latex": (
        "-\\mathrm{zscore}\\left["
        "\\left(\\frac{\\sigma_{10}(V)}{\\mu_{10}(V)}-\\frac{\\sigma_{40}(V)}{\\mu_{40}(V)}\\right)"
        "-\\left(\\frac{\\sigma_{10}(r)}{\\mu_{10}(r)}-\\frac{\\sigma_{40}(r)}{\\mu_{40}(r)}\\right)"
        "\\right]"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 42,
    "notes": (
        "Cross-sectional divergence between short-vs-long coefficient of "
        "variation of volume and of returns. Positive raw divergence means "
        "volume uncertainty is expanding relative to price uncertainty "
        "(accumulation); negative means price uncertainty is expanding "
        "without volume support (fragile). Sign is flipped so longs are "
        "accumulation regimes and shorts are fragile moves. Market-neutral "
        "via cross-sectional z-score."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional z-score of volume/price vol-regime divergence."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(close, close.shift(1)) - 1.0

    eps = 1e-9

    # Short-window coefficients of variation
    vol_mean_s = ts_mean(volume, 10)
    vol_std_s = ts_std(volume, 10)
    cv_vol_s = safe_div(vol_std_s, vol_mean_s + eps)

    ret_mean_s = ts_mean(ret, 10)
    ret_std_s = ts_std(ret, 10)
    cv_ret_s = safe_div(ret_std_s, ret_mean_s.abs() + eps)

    # Long-window coefficients of variation
    vol_mean_l = ts_mean(volume, 40)
    vol_std_l = ts_std(volume, 40)
    cv_vol_l = safe_div(vol_std_l, vol_mean_l + eps)

    ret_mean_l = ts_mean(ret, 40)
    ret_std_l = ts_std(ret, 40)
    cv_ret_l = safe_div(ret_std_l, ret_mean_l.abs() + eps)

    vol_div = cv_vol_s - cv_vol_l
    ret_div = cv_ret_s - cv_ret_l

    divergence = vol_div - ret_div

    # Cross-sectional z-score, sign-flipped (long accumulation, short fragile)
    return -zscore(divergence)