"""crypto VOLUME: volume-ranked short-term reversal."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversal",
    "nickname": "量能加权短期反转",
    "theme": ["volume"],
    "formula_latex": "-\\frac{\\Delta_5 close}{close_{t-5}} \\times \\mathrm{ts\\_rank}(volume,20)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative 5-day return multiplied by rolling volume rank; high-volume recent moves are faded.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    ret_5 = safe_div(delta(close, 5), close.shift(5))
    vol_rank = ts_rank(volume, 20)
    return -ret_5 * vol_rank