"""crypto REVERSAL/VOLATILITY: short-term reversal conditioned on high-low range expansion."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_range_reversal_vol",
    "nickname": "区间反转波动",
    "theme": ["reversal", "volatility"],
    "formula_latex": "-\\frac{C_t-C_{t-5}}{C_{t-5}}\\cdot\\frac{H_t-L_t}{\\mathrm{tsmean}_{20}(H-L)}",
    "columns_required": ["close", "high", "low"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 21,
    "notes": "Negative 5-bar return multiplied by current high-low range relative to its 20-bar mean; cross-sectionally z-scored.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return range-conditioned short-term reversal aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex(index=close.index, columns=close.columns)
    low = panel["low"].astype(float).reindex(index=close.index, columns=close.columns)

    ret5 = safe_div(delta(close, 5), close.shift(5))
    hl_range = high - low
    range_ratio = safe_div(hl_range, ts_mean(hl_range, 20))

    raw = -ret5 * range_ratio
    return zscore(raw)