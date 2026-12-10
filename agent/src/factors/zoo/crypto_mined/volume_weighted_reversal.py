"""crypto VOLUME: volume-weighted intraday reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversal",
    "nickname": "成交量加权日内反转",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{Decay}_5\left(\frac{C-O}{O}\cdot(\mathrm{ts\_rank}(V,20)-0.5)\right)",
    "columns_required": ["open", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative intraday return weighted by recent volume rank, capturing volume-confirmed overreaction reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-weighted intraday reversal signal."""
    close = panel["close"].astype(float)
    open_ = panel["open"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    intraday_ret = safe_div(close - open_, open_)
    vol_rank = ts_rank(volume, 20)
    raw = -intraday_ret * (vol_rank - 0.5)
    return decay_linear(raw, 5)