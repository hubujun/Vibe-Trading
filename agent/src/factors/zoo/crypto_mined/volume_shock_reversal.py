"""crypto VOLUME: high-volume post-move reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, signed_power, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_shock_reversal",
    "nickname": "Volume Shock Reversal",
    "theme": ["volume"],
    "formula_latex": r"-ts\_rank(volume,20)\cdot\mathrm{sign}(r_{5})\sqrt{|r_{5}|}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Five-day reversal weighted by the rolling percentile of current volume; high volume amplifies the reversal signal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    ret5 = safe_div(delta(close, 5), close.shift(5), eps=1e-12)
    vol_rank = ts_rank(volume, 20)

    return -signed_power(ret5, 0.5) * vol_rank