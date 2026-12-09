"""crypto VOLUME: volume-price correlation stress."""

import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_corr, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_stress",
    "nickname": "量价相关压力",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{corr}_{10}(\\Delta V_t, r_t)\\left(\\mathrm{tsrank}_{20}\\left(\\frac{V_t}{\\bar V_{20,t}}\\right)-0.5\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 40,
    "notes": "Negative volume-return correlation stressed by high relative volume activity.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    ret = safe_div(delta(close, 1), close.shift(1))
    dvol = delta(volume, 1)
    corr = ts_corr(dvol, ret, 10)
    rel_volume = safe_div(volume, ts_mean(volume, 20))
    stress = ts_rank(rel_volume, 20)
    signal = -corr * (stress - 0.5)
    return decay_linear(signal, 5)