"""crypto MOMENTUM/VOLUME: price-volume acceleration correlation."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_accel",
    "nickname": "Volume price acceleration",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\mathrm{ts\\_corr}\\left(\\frac{\\Delta close}{close_{t-1}},\\frac{\\Delta volume}{\\mathrm{ts\\_mean}(volume,20)},10\\right)\\left(\\frac{close}{\\mathrm{ts\\_mean}(close,20)}-1\\right),5\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 35,
    "notes": "Rolling correlation of price returns and volume changes, multiplied by 20-bar price trend and rank-normalized.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    price_ret = safe_div(delta(close, 1), close.shift(1))
    volume_chg = safe_div(delta(volume, 1), ts_mean(volume, 20))
    volume_price_corr = ts_corr(price_ret, volume_chg, 10)
    trend = safe_div(close, ts_mean(close, 20)) - 1.0
    return rank(ts_mean(volume_price_corr * trend, 5))