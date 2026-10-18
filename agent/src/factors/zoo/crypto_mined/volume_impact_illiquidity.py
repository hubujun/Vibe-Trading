"""crypto VOLUME: volume-normalized squared price impact."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_impact_illiquidity",
    "nickname": "单位成交量价格冲击",
    "theme": ["volume"],
    "formula_latex": r"\operatorname{ts\_mean}\left(\frac{(C_t-C_{t-1})^2}{V_t},5\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 4,
    "min_warmup_bars": 6,
    "notes": "Five-day average of squared close change per unit volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    dclose = delta(close, 1)
    impact = safe_div(dclose * dclose, volume)

    return ts_mean(impact, 5)