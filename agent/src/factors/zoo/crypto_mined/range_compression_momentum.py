"""crypto VOLATILITY/MOMENTUM: range compression with volume and momentum confirmation."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_range_compression_momentum",
    "nickname": "波动压缩突破动量",
    "theme": ["volatility", "momentum", "volume"],
    "formula_latex": r"-\left(\mathrm{rank}\left(\frac{\mathrm{ts\_mean}((H-L)/C,5)}{\mathrm{ts\_mean}((H-L)/C,20)}\right)-\frac{1}{2}\right)\left(\mathrm{rank}\left(\frac{\mathrm{ts\_mean}(V,5)}{\mathrm{ts\_mean}(V,20)}\right)-\frac{1}{2}\right)\left(\mathrm{rank}\left(\frac{C_t}{\mathrm{ts\_mean}(C,20)}-1\right)-\frac{1}{2}\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Favours assets with compressed short-term range, rising volume, and positive medium-term momentum, interpreted as breakout continuation.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return range-compression breakout score."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    rng = safe_div(high - low, close)
    compression = safe_div(ts_mean(rng, 5), ts_mean(rng, 20))
    vol_trend = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    mom = safe_div(close, ts_mean(close, 20)) - 1.0

    return -(rank(compression) - 0.5) * (rank(vol_trend) - 0.5) * (rank(mom) - 0.5)