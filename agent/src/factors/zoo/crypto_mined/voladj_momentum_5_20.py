"""crypto MOMENTUM: volatility-adjusted 5-day close momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "crypto_mined_voladj_momentum_5_20",
    "nickname": "波动调整动量",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\mathrm{ts\_mean}(r_t,5)}{\mathrm{ts\_std}(r_t,20)},\quad r_t=\frac{C_t-C_{t-1}}{C_{t-1}}",
    "columns_required": ["close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Five-bar mean close return divided by its twenty-bar return volatility.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volatility-adjusted close momentum aligned to close."""
    close = panel["close"].astype(float)
    returns = safe_div(delta(close, 1), close.shift(1))
    factor = safe_div(ts_mean(returns, 5), ts_std(returns, 20))
    return factor.replace([np.inf, -np.inf], np.nan)