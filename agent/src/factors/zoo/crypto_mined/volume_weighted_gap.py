"""crypto VOLUME: close deviation from decayed volume-weighted typical price."""

import pandas as pd

from src.factors.base import decay_linear, safe_div

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_gap",
    "nickname": "量价加权偏离",
    "theme": ["volume"],
    "formula_latex": "\\frac{\\mathrm{close}_t}{\\mathrm{DWMA}_{12}(\\mathrm{TP}\\,V)/\\mathrm{DWMA}_{12}(V)} - 1",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 12,
    "min_warmup_bars": 12,
    "notes": "Close relative to a 12-bar decayed volume-weighted typical price; positive means price sits above recent volume-weighted value.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    typical = (high + low + close) / 3.0
    weighted_num = decay_linear(typical * volume, 12)
    weighted_den = decay_linear(volume, 12)
    vw_tp = safe_div(weighted_num, weighted_den)

    return safe_div(close, vw_tp) - 1.0