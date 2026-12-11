"""crypto VOLUME: volume-weighted short-term reversal."""

import pandas as pd

from src.factors.base import decay_linear, safe_div, signed_power, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversal",
    "nickname": "Volume-Weighted Reversal",
    "theme": ["volume"],
    "formula_latex": r"-\operatorname{decay}_{3}\left( \operatorname{sgn}(r_t)\sqrt{|r_t|} \cdot z\left(\frac{V_t}{\operatorname{tsmean}_{20}(V)_t}\right) \right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 22,
    "notes": "Short-term reversal amplified by cross-sectional abnormal volume; high values favor prior high-volume down moves.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    ret_1 = safe_div(close, close.shift(1)) - 1.0
    vol_ratio = safe_div(volume, ts_mean(volume, 20))
    vol_z = zscore(vol_ratio)
    raw = -signed_power(ret_1, 0.5) * vol_z
    return decay_linear(raw, 3)