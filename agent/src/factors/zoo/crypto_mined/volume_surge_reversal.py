"""crypto VOLUME: volume surge exhaustion reversal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_surge_reversal",
    "nickname": "放量衰竭反转",
    "theme": ["volume"],
    "formula_latex": (
        "-\\,z\\!\\left(\\frac{\\bar{V}_{3}}{\\bar{V}_{30}}\\right)\\cdot"
        "\\mathrm{sign}\\!\\left(r_{5}\\right)"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 31,
    "notes": (
        "Cross-sectional z-score of the 3-bar vs 30-bar volume ratio, flipped by "
        "the sign of the 5-bar price return. Large volume bursts that accompany a "
        "sharp move are treated as exhaustion (short the up-move, buy the "
        "down-move); the composite is decay-smoothed over 3 bars."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-surge exhaustion score, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret5 = safe_div(delta(close, 5), close.shift(5))
    rel_vol = safe_div(ts_mean(volume, 3), ts_mean(volume, 30))

    surge = zscore(rel_vol)
    raw = -surge * np.sign(ret5)
    return zscore(decay_linear(raw, 3))