"""crypto VOLUME: negative return-volume coupling."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_coupling",
    "nickname": "量价耦合反转",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{ts\\_corr}_{20}\\left(\\frac{\\Delta C}{C_{-1}},\\frac{V}{\\mathrm{mean}_{20}(V)}-1\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 20,
    "min_warmup_bars": 21,
    "notes": "Negative 20-bar correlation between returns and volume surprises; captures volume-return divergence.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative rolling correlation of returns and abnormal volume."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    returns = safe_div(delta(close, 1), close.shift(1))
    volume_surprise = safe_div(volume, ts_mean(volume, 20)) - 1.0
    coupling = ts_corr(returns, volume_surprise, 20)
    return -coupling