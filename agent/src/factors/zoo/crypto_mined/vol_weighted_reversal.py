"""crypto VOLUME: volume-weighted short-horizon reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_vol_weighted_reversal",
    "nickname": "量权反转",
    "theme": ["volume"],
    "formula_latex": "-\\operatorname{rank}_{30}\\!\\left(\\overline{V}_{5}\\right)\\cdot\\frac{\\sum_{i} w_i\\, r_{t-i}\\, V_{t-i}}{\\sum_{i} w_i\\, V_{t-i}}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 35,
    "notes": (
        "Volume-weighted average of simple returns over 5 bars (high-turnover bars "
        "dominate), negated and scaled by the time-series rank of recent average "
        "volume. Captures overreaction on heavy-volume pushes: the stronger the "
        "volume participation, the stronger the expected snap-back."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negated, volume-rank-weighted volume-weighted 5-bar return."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    vw_ret = safe_div(ts_mean(ret * volume, 5), ts_mean(volume, 5))

    vol_weight = ts_rank(ts_mean(volume, 5), 30)

    return -vw_ret * vol_weight