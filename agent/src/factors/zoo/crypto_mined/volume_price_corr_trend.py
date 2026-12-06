"""crypto VOLUME: rolling price-volume correlation trend confirmation."""

import pandas as pd

from src.factors.base import delta, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_trend",
    "nickname": "价量相关性趋势确认",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{ts\\_corr}(\\Delta close, volume, n) \\cdot \\mathrm{ts\\_rank}(volume, n)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 20,
    "min_warmup_bars": 20,
    "notes": "Combines rolling price-change/volume correlation with volume rank, favoring moves confirmed by high relative volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return price-volume correlation trend confirmation aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    n = 20
    price_change = delta(close, 1)
    corr = ts_corr(price_change, volume, n)
    vol_rank = ts_rank(volume, n)
    return corr * vol_rank