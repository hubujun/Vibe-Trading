from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto alpha: volatility-adjusted volume-price divergence term structure.

Idea: for each coin, compute the rolling correlation between signed volume
(volume signed by the sign of the return) and the magnitude of the return
(absolute return). High positive values mean large moves are backed by
directional volume flow (informed trading); low/negative values mean big
moves happen on muted or contrarian volume (noise / exhaustion).

To make it market-neutral and cross-sectionally discriminating, we take the
*change* in this correlation over a short window and scale by realized
volatility. This isolates a shift in the informativeness of volume rather
than a level bet on trend or direction.

Theme: microstructure (volume-flow informativeness regime shift).
"""


import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_signed_volume_informativeness_shift",
    "nickname": "Signed Volume Informativeness Shift",
    "theme": ["microstructure"],
    "formula_latex": (
        "\\mathrm{zscore}\\left("
        "\\frac{\\Delta_{5}\\,\\mathrm{corr}_{15}"
        "\\left(\\mathrm{sgn}(r_t)\\cdot V_t,\\;|r_t|\\right)}"
        "{\\sigma_{20}(r)+\\epsilon}\\right)"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 40,
    "notes": (
        "Signed volume (volume * sign of return) correlated with absolute "
        "return over 15 bars measures how much directional flow accompanies "
        "large moves. The 5-bar change of this correlation, normalized by "
        "20-bar realized vol, captures a regime shift in volume "
        "informativeness. Cross-sectionally z-scored, market-neutral, "
        "orthogonal to plain volume-price correlation (which uses unsigned "
        "volume change vs signed return) and to BAB/RMW/reversal."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the cross-sectional z-score of signed-volume informativeness shift."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(close.diff(), close.shift(1))
    abs_ret = ret.abs()
    signed_vol = volume * ret.apply(lambda s: s.clip(-1, 1).apply(
        lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
    ))

    # How informative is directional volume about move magnitude?
    info = ts_corr(signed_vol, abs_ret, 15)

    # 5-bar change in informativeness, scaled by realized vol (unit-free)
    info_shift = info.diff(5)
    vol_scale = ts_std(ret, 20) + 1e-6
    signal = safe_div(info_shift, vol_scale)

    return zscore(signal)