"""crypto MOMENTUM: intrabar body persistence with volume confirmation."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_body_range_persistence",
    "nickname": "实体区间持续性",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{decay}_3\\left(\\mathrm{tsmean}_5\\left(\\frac{\\mathrm{close}-\\mathrm{open}}{\\mathrm{high}-\\mathrm{low}}\\right)\\cdot\\frac{\\mathrm{tsmean}_5(\\mathrm{volume})}{\\mathrm{tsmean}_{20}(\\mathrm{volume})}\\right)\\right)",
    "columns_required": ["close", "open", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 23,
    "notes": "Signed intrabar body relative to range, averaged over 5 bars and confirmed by volume trend; positive for persistent buying pressure.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    body_location = safe_div(close - open_, high - low)
    volume_trend = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    persistence = ts_mean(body_location, 5) * volume_trend
    return rank(decay_linear(persistence, 3))