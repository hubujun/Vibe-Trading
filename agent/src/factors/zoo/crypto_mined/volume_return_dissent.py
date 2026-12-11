"""crypto VOLUME: volume-return dissent score."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_dissent",
    "nickname": "Volume Return Dissent",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{tscorr}\left(\frac{\Delta_1 close}{close_{t-1}},\frac{volume_t}{tsmean(volume,20)}-1,20\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 21,
    "notes": "Negative rolling correlation between daily returns and abnormal volume; high score indicates price moves not confirmed by volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negative rolling volume-return correlation."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    vol_surprise = safe_div(volume, ts_mean(volume, 20)) - 1.0

    return -ts_corr(ret1, vol_surprise, 20)