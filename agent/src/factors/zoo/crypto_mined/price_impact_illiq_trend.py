"""crypto LIQUIDITY: Amihud-style price-impact trend."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_mean, zscore

__alpha_meta__ = {
    "id": "crypto_mined_price_impact_illiq_trend",
    "nickname": "价格冲击流动性趋势",
    "theme": ["liquidity", "microstructure"],
    "formula_latex": (
        "-z\\left(\\frac{\\overline{\\lambda}^{(5)}}"
        "{\\overline{\\lambda}^{(30)}}\\right),\\quad "
        "\\lambda_t=\\frac{|r_t|}{P_t V_t}"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 33,
    "notes": (
        "Amihud price-impact proxy lambda = |return| / dollar volume measures "
        "how much price moves per unit of traded value. The ratio of its 5-day "
        "mean to its 30-day mean captures whether a coin is becoming more or "
        "less liquid; the factor is short deteriorating liquidity and long "
        "improving liquidity. Self-normalised, so it is immune to the huge "
        "cross-coin differences in raw volume levels."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Negative rank of the short/long Amihud illiquidity ratio."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    dollar_vol = close * volume
    impact = safe_div(ret1.abs(), dollar_vol)

    short_impact = ts_mean(impact, 5)
    long_impact = ts_mean(impact, 30)
    illiq_ratio = safe_div(short_impact, long_impact)

    return -zscore(illiq_ratio)