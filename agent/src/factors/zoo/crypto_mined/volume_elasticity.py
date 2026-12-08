"""crypto VOLUME: price impact per unit of abnormal volume."""

import pandas as pd

from src.factors.base import decay_linear, delta, rank, safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_volume_elasticity",
    "nickname": "量价弹性",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\frac{\\mathrm{Std}_{10}(r_t)}{\\mathrm{Decay}_5\\left(\\frac{\\mathrm{MA}_5(V)_t}{\\mathrm{MA}_{20}(V)_t}\\right)}\\right),\\; r_t=\\frac{C_t-C_{t-1}}{C_{t-1}}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 30,
    "notes": "Cross-sectional rank of return volatility divided by decayed short-to-long volume surprise; captures volume elasticity of price moves.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    ret = safe_div(delta(close, 1), close.shift(1))
    vol_surprise = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    price_impact = safe_div(ts_std(ret, 10), decay_linear(vol_surprise, 5))
    return rank(price_impact)