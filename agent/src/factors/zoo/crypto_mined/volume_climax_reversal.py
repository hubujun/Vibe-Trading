"""crypto VOLUME: volume climax reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_climax_reversal",
    "nickname": "Volume Climax Reversal",
    "theme": ["volume"],
    "formula_latex": "-\\left(\\mathrm{rank}_t\\left[\\mathrm{mean}_5\\left(\\frac{V_t}{\\mathrm{mean}_{20}(V_t)} r_t\\right)\\right] - 0.5\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 25,
    "notes": "Cross-sectional reversal of high-volume return impulses.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close)
    vol_ratio = safe_div(volume, ts_mean(volume, 20))
    signal = ts_mean(vol_ratio * ret, 5)
    return -(rank(signal) - 0.5)