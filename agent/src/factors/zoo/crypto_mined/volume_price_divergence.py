"""crypto VOLUME: volume-price divergence from rolling correlation."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_divergence",
    "nickname": "量价背离",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(-\\mathrm{ts\\_corr}(\\Delta V_t, r_t, 20)\\right),\\quad r_t=\\frac{C_t-C_{t-1}}{C_{t-1}}",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 40,
    "notes": "Negative rolling correlation between volume changes and returns; high rank means volume expands more on down moves than up moves.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    vol_chg = safe_div(delta(volume, 1), ts_mean(volume, 20))
    signal = -ts_corr(vol_chg, ret, 20)
    return rank(signal).reindex(index=close.index, columns=close.columns)