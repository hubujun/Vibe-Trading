"""crypto VOLUME: high-volume close-to-close return capitulation reversal."""

import pandas as pd

from src.factors.base import decay_linear, delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_capitulation_reversal",
    "nickname": "放量 capitulation 反转",
    "theme": ["volume"],
    "formula_latex": "\\operatorname{rank}\\left(\\operatorname{decay\\_linear}\\left(-\\frac{V_t}{\\overline{V}_{20,t}}\\cdot\\frac{C_t-C_{t-1}}{C_{t-1}},5\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Ranks recent negative volume-weighted returns, favoring high-volume selloffs for reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a reversal score from volume-weighted close-to-close returns."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    prev_close = close - delta(close, 1)
    returns = safe_div(delta(close, 1), prev_close)
    volume_ratio = safe_div(volume, ts_mean(volume, 20))

    capitulation = -(volume_ratio * returns)
    return rank(decay_linear(capitulation, 5))