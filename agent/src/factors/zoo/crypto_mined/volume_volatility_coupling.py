"""crypto VOLUME: volume-volatility coupling with volume trend."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_volatility_coupling",
    "nickname": "量价波动耦合",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{rank}\left(\mathrm{TSCorr}(r_t^2,V_t,20)\right)\times\left(\mathrm{rank}\left(\frac{\mathrm{TSMean}(V,5)}{\mathrm{TSMean}(V,20)}-1\right)-0.5\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Recent volume trend amplifies the 20-bar correlation between squared returns and volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-volatility coupling, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    ret = safe_div(delta(close, 1), close.shift(1))
    ret_sq = ret * ret

    corr = ts_corr(ret_sq, volume, 20)

    vol_short = ts_mean(volume, 5)
    vol_long = ts_mean(volume, 20)
    vol_trend = safe_div(vol_short, vol_long) - 1.0

    corr_score = rank(corr)
    trend_score = rank(vol_trend) - 0.5
    return corr_score * trend_score