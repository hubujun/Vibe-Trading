"""crypto VOLUME: volume-ranked short-term reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_climax_reversal",
    "nickname": "Volume Climax Reversal",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{ts\_rank}_{20}(\mathrm{Volume}_t)\cdot\frac{\Delta_3 \mathrm{Close}_t}{\mathrm{ts\_mean}_3(\mathrm{Close}_t)}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Short-term price reversal multiplied by the time-series percentile of volume; large volume spikes with recent price moves receive stronger reversal signals.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)
    price_move = safe_div(delta(close, 3), ts_mean(close, 3))
    volume_rank = ts_rank(volume, 20)
    return -volume_rank * price_move