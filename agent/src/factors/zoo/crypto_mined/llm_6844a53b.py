from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto microstructure: order-flow asymmetry via signed volume imbalance.

Measures whether up-bars are being driven by heavier volume than down-bars
over a rolling window, but normalizes by total volume so the factor is
direction-neutral in aggregate. Cross-sectional rank isolates coins where
recent buying pressure is unusually concentrated relative to peers, which
tends to mean-revert at daily frequency in crypto.
"""


import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_signed_volume_imbalance",
    "nickname": "Signed Volume Imbalance",
    "theme": ["microstructure", "volume"],
    "formula_latex": (
        "-\\mathrm{zscore}\\left("
        "\\frac{\\sum_{i=1}^{10} \\mathrm{sign}(r_{t-i}) \\cdot V_{t-i}}"
        "{\\sum_{i=1}^{10} V_{t-i}}"
        "\\right)"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 12,
    "notes": (
        "10-day signed-volume imbalance: sum of sign(return)*volume divided "
        "by total volume. Fades coins with heavy recent buy-side dominance "
        "and buys coins with heavy sell-side dominance (mean-reversion of "
        "order-flow imbalance). Cross-sectional z-score for market neutrality."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative z-score of 10-day signed volume imbalance."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    sign_ret = ret.apply(lambda s: s.clip(-1.0, 1.0).where(s.abs() > 1e-9, 0.0))

    signed_vol = sign_ret * volume
    num = signed_vol.rolling(10, min_periods=8).sum()
    den = volume.rolling(10, min_periods=8).sum()
    imbalance = safe_div(num, den)

    return -zscore(imbalance)