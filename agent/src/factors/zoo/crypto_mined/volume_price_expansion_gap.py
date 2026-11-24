"""crypto VOLUME: volume expansion versus price expansion divergence."""

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_expansion_gap",
    "nickname": "量价扩张背离",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{zscore}\\left(\\mathrm{Decay}_5\\left(\\frac{\\mathrm{MA}_5(V)}{\\mathrm{MA}_{20}(V)}-\\frac{\\mathrm{MA}_5(C)}{\\mathrm{MA}_{20}(C)}\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 24,
    "notes": "Cross-sectional z-score of smoothed volume-expansion minus price-expansion. Positive values indicate volume accelerating without matching price acceleration.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute the volume-expansion versus price-expansion gap."""
    close = panel["close"].astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    volume_ratio = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    price_ratio = safe_div(ts_mean(close, 5), ts_mean(close, 20))
    expansion_gap = volume_ratio - price_ratio

    return zscore(decay_linear(expansion_gap, 5))