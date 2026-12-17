"""crypto VOLUME: Amihud-style illiquidity trend."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_amihud_liquidity",
    "nickname": "成交量Amihud非流动性趋势",
    "theme": ["volume"],
    "formula_latex": "-\\mathrm{decay}_3\\left( \\mathrm{ts\\_rank}_{20}\\left( \\mathrm{mean}_{10}\\left( \\frac{(\\Delta C)^2}{V} \\right) \\right) \\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 35,
    "notes": "Negative rolling rank of smoothed squared return per unit volume, capturing improvement in liquidity.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = delta(close, 1)
    ret_sq = ret * ret
    amihud = safe_div(ret_sq, volume)

    amihud_ma = ts_mean(amihud, 10)
    ranked = ts_rank(amihud_ma, 20)

    raw = -ranked
    return decay_linear(raw, 3)