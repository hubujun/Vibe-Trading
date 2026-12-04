"""crypto VOLUME: volume-normalized price impact."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_impact",
    "nickname": "量能价格冲击",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{ts\\_mean}\\left(\\frac{|\\Delta close_t / close_{t-1}|}{volume_t},20\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 20,
    "notes": "Negative 20-bar average absolute return per unit volume; captures volume-adjusted price impact.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative volume-normalized price impact, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    ret1 = safe_div(delta(close, 1), close.shift(1))
    impact = safe_div(ret1.abs(), volume)
    return -ts_mean(impact, 20)