from __future__ import annotations
# auto-injected imports (factor_miner)
from src.factors.base import rank, zscore, ts_rank, ts_corr, ts_cov, ts_mean, ts_std, ts_max, ts_min, ts_argmax, ts_argmin, delta, decay_linear, safe_div, signed_power, scale, vwap

"""crypto microstructure: volume-weighted price dispersion (VWPD) alpha."""


import pandas as pd


__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_price_dispersion",
    "nickname": "Volume-Weighted Price Dispersion",
    "theme": ["microstructure"],
    "formula_latex": r"-\mathrm{rank}\!\left(\frac{\mathrm{Std}_n(R)\cdot \mathrm{Std}_n(V)}{\mathrm{Mean}_n(V)\cdot \mathrm{Std}_n(|R|)}\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 25,
    "notes": "Cross-sectionally ranks coins by the ratio of return-volatility*volume-volatility to mean-volume*abs-return-volatility. Coins whose volume spikes are decoupled from price movement (high ratio) are shorted; coins with tight coupling are longed.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Volume-weighted price dispersion factor."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    abs_ret = ret.abs()

    ret_std = ts_std(ret, 20)
    vol_std = ts_std(volume, 20)
    vol_mean = ts_mean(volume, 20)
    absret_std = ts_std(abs_ret, 20)

    numerator = ret_std * vol_std
    denominator = vol_mean * absret_std

    dispersion = safe_div(numerator, denominator)
    dispersion = dispersion.replace([float("inf"), float("-inf")], float("nan"))

    signal = -rank(zscore(dispersion))
    return signal