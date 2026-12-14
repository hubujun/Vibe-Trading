"""crypto VOLUME: volume-weighted price gap versus close."""

import pandas as pd

from src.factors.base import safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_vwap_gap",
    "nickname": "量价均价偏离",
    "theme": ["volume"],
    "formula_latex": r"\frac{C-\mathrm{VWAP}_{10}}{\mathrm{VWAP}_{10}}\mathrm{tsrank}_{20}(V)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 20,
    "notes": "Close deviation from a 10-bar volume-weighted typical price, scaled by volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return close gap to volume-weighted typical price, scaled by volume rank."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    typical = (high + low + close) / 3.0
    vwap_proxy = safe_div(ts_mean(typical * volume, 10), ts_mean(volume, 10))
    gap = safe_div(close - vwap_proxy, vwap_proxy)

    return gap * ts_rank(volume, 20)