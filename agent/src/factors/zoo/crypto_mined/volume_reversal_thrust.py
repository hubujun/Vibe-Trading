"""crypto VOLUME: volume-ranked short-term return reversal thrust."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_reversal_thrust",
    "nickname": "量能反转推力",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{ts\_mean}_{5}\left(\mathrm{ts\_rank}_{20}(V_t)\cdot\frac{\Delta_1 C_t}{C_{t-1}}\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "High-volume price moves are treated as crowded and mean-reverting; low-volume moves carry less weight.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-confirmed reversal score aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    ret = safe_div(delta(close, 1), close.shift(1))
    vol_rank = ts_rank(volume, 20)
    return -ts_mean(vol_rank * ret, 5)