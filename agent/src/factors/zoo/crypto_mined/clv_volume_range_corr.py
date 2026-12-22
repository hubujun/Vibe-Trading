"""crypto VOLUME/MICROSTRUCTURE: close-location vs volume ratio correlation with range rank."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_corr, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_clv_volume_range_corr",
    "nickname": "量价区间共振",
    "theme": ["volume", "microstructure"],
    "formula_latex": "\\mathrm{corr}_{10}(\\mathrm{CLV}, \\mathrm{VR}) \\cdot \\mathrm{rank}_{20}(\\mathrm{RR})",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 40,
    "notes": "CLV measures close location within the bar range; VR is volume relative to its 20-bar mean; RR is range relative to its 20-bar mean. Correlation captures whether buying pressure coincides with volume expansion, scaled by range-expansion rank. NaNs propagate.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return correlation between close location and volume ratio, scaled by range rank."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    clv = safe_div((close - low) - (high - close), high - low)
    bar_range = high - low
    range_ratio = safe_div(bar_range, ts_mean(bar_range, 20))
    vol_ratio = safe_div(volume, ts_mean(volume, 20))

    corr = ts_corr(clv, vol_ratio, 10)
    range_rank = ts_rank(range_ratio, 20)

    return corr * range_rank