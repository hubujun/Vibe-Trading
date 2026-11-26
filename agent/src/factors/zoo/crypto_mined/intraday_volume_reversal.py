"""crypto reversal: intraday open-close reversal gated by volume surprise."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_intraday_volume_reversal",
    "nickname": "Intraday Volume Reversal",
    "theme": ["reversal", "volume"],
    "formula_latex": r"-\frac{close-open}{open}\cdot\mathrm{rank}\left(\frac{volume}{\mathrm{tsmean}(volume,5)}\right)",
    "columns_required": ["close", "open", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 1,
    "min_warmup_bars": 5,
    "notes": "Fades the open-to-close return, with the fade scaled by cross-sectional volume surprise.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float).reindex(index=close.index, columns=close.columns)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)
    intraday = safe_div(close - open_, open_)
    vol_avg = ts_mean(volume, 5)
    vol_surprise = safe_div(volume, vol_avg)
    return -intraday * rank(vol_surprise)