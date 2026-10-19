"""crypto VOLUME: volume acceleration versus price momentum divergence."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_accel_price_divergence",
    "nickname": "成交量加速与价格动量背离",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{rank}\left(\frac{\mathrm{ts\_mean}(V,5)-\mathrm{ts\_mean}(V,20)}{\mathrm{ts\_mean}(V,20)}\right)-\mathrm{rank}\left(\frac{\Delta C_{10}}{\mathrm{ts\_mean}(C,20)}\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 25,
    "notes": "Cross-sectional divergence between short-term volume acceleration and price momentum.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return rank divergence between volume acceleration and price momentum."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex_like(close)

    vol_accel = safe_div(
        ts_mean(volume, 5) - ts_mean(volume, 20),
        ts_mean(volume, 20),
    )
    price_mom = safe_div(delta(close, 10), ts_mean(close, 20))

    return rank(vol_accel) - rank(price_mom)