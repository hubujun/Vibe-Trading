"""crypto VOLUME: abnormal volume versus price-change correlation reversal."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_abnormal_volume_return_corr",
    "nickname": "异常量能收益相关反转",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{ts\\_corr}\\left(\\frac{V_t}{\\mathrm{ts\\_mean}(V_t,20)},\\Delta C_t,10\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 30,
    "notes": "Negative rolling correlation between relative volume surprise and one-bar close change.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return reversal signal from abnormal volume/return co-movement."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    rel_volume = safe_div(volume, ts_mean(volume, 20))
    price_change = delta(close, 1)
    return -ts_corr(rel_volume, price_change, 10)