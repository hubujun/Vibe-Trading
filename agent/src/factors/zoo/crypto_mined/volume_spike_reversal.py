"""crypto VOLUME: volume-spike reversal rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_spike_reversal",
    "nickname": "放量下跌反转",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{ts\_rank}(V_t,20)\times \mathrm{ts\_rank}\left(-\frac{\Delta_5 C_t}{C_{t-5}},20\right)",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 25,
    "notes": "High when volume is elevated and the 5-bar return is in its low historical rank, capturing volume-backed reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    ret5 = safe_div(delta(close, 5), close.shift(5))
    neg_ret_rank = ts_rank(-ret5, 20)
    vol_rank = ts_rank(volume, 20)
    return vol_rank * neg_ret_rank