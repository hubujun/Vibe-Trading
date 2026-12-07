"""crypto VOLUME: volume-weighted range reversal."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_range_reversal",
    "nickname": "Volume-weighted range reversal",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{rank}\left(\mathrm{tsmean}_{5}\left(\frac{\mathrm{high}-\mathrm{low}}{\mathrm{close}} \times \mathrm{rank}\left(\frac{\mathrm{volume}}{\mathrm{tsmean}_{20}(\mathrm{volume})}\right)\right)\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Mean-reversal signal: high recent range with above-baseline volume is penalized.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    rel_range = safe_div(high - low, close)
    vol_baseline = ts_mean(volume, 20)
    vol_rank = rank(safe_div(volume, vol_baseline))
    weighted_range = ts_mean(rel_range * vol_rank, 5)
    return -rank(weighted_range)