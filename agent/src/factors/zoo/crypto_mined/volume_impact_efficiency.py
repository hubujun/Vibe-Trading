"""Volume-adjusted price-impact efficiency factor."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_impact_efficiency",
    "nickname": "成交量冲击效率",
    "theme": ["volume", "liquidity"],
    "formula_latex": r"\mathrm{rank}\left(\frac{\mathrm{volume}_t}{\mathrm{ts\_mean}(\mathrm{volume},20)}\right)\cdot \left(1-\mathrm{rank}\left(\mathrm{ts\_mean}\left(\frac{r_t^2}{\mathrm{volume}_t/\mathrm{ts\_mean}(\mathrm{volume},20)},5\right)\right)\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Favors high relative volume with low recent squared-return impact per unit of relative volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret = safe_div(delta(close, 1), close.shift(1))
    rel_volume = safe_div(volume, ts_mean(volume, 20))
    impact = safe_div(ret * ret, rel_volume)
    impact_avg = ts_mean(impact, 5)
    return rank(rel_volume) * (1.0 - rank(impact_avg))