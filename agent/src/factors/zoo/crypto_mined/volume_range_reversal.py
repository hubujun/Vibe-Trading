"""crypto VOLUME: volume-confirmed intraday reversal pressure."""

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_reversal",
    "nickname": "量能区间反转",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(-\\frac{\\mathrm{close}-\\mathrm{low}}{\\mathrm{high}-\\mathrm{low}}\\cdot\\frac{\\mathrm{volume}}{\\mathrm{ts\\_mean}(\\mathrm{volume},20)}\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Negative intraday close location weighted by relative volume; high closes on elevated volume are faded.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cross-sectional rank of volume-confirmed range reversal."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    close_loc = safe_div(close - low, high - low, eps=1e-12)
    rel_vol = safe_div(volume, ts_mean(volume, 20), eps=1e-12)
    raw = -1.0 * close_loc * rel_vol
    return rank(raw)