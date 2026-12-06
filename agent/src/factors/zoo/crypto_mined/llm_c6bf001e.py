from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto microstructure: volume-weighted intraday range compression breakout."""


import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_volume_range_compression",
    "nickname": "Volume-Weighted Range Compression",
    "theme": ["microstructure"],
    "formula_latex": r"-\mathrm{rank}\left(\mathrm{Corr}(\mathrm{rank}(\Delta \ln V), \mathrm{rank}(\frac{|\Delta \ln C|}{\mathrm{std}(\Delta \ln C, 20)}), 15)\right) \cdot \mathrm{rank}(\mathrm{ts\_rank}(\mathrm{std}(\Delta \ln C, 5), 20))",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Cross-sectional alpha combining volume-return-volatility correlation with short-term realized-vol compression. Long coins where volume expansion is negatively correlated with return magnitude (accumulation under quiet tape) and volatility is compressed near 20d lows; short the opposite regime.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    abs_ret = ret.abs()
    vol_ret = ts_std(ret, 20)
    norm_abs_ret = safe_div(abs_ret, vol_ret)

    dlog_vol = delta(volume.apply(lambda s: s.clip(lower=1e-12)), 1)
    log_vol = (volume.clip(lower=1e-12)).apply(lambda s: s)
    import numpy as np
    dlog_vol = pd.DataFrame(
        np.diff(np.log(volume.clip(lower=1e-12).values), axis=0, prepend=np.nan),
        index=volume.index,
        columns=volume.columns,
    )

    # Volume expansion vs. return magnitude correlation:
    # negative corr => volume rising while |ret| is quiet => accumulation
    corr_vr = ts_corr(dlog_vol, norm_abs_ret, 15)

    # Short-horizon realized vol regime: compressed vol => potential breakout
    rv_5 = ts_std(ret, 5)
    rv_rank = ts_rank(rv_5, 20)

    # Cross-sectional standardized combination
    acc_signal = -zscore(corr_vr)
    compression = -zscore(rv_rank)

    raw = acc_signal * 0.6 + compression * 0.4

    # Cross-sectional demean via rank to ensure market neutrality
    factor = rank(raw) - 0.5
    return factor