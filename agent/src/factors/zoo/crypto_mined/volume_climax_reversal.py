"""crypto VOLUME: volume surge reversal factor."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_climax_reversal",
    "nickname": "Volume Climax Reversal",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{rank}\left(\frac{V_t}{\mathrm{tsmean}_{20}(V)_t}\right)\left(1-\mathrm{rank}\left(\frac{C_t-C_{t-1}}{C_{t-1}}\right)\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "High when a volume surge accompanies a negative one-day return, capturing reversal potential.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-surge reversal score aligned to the close panel."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    vol_surge = safe_div(volume, ts_mean(volume, 20))

    return rank(vol_surge) * (1.0 - rank(ret))