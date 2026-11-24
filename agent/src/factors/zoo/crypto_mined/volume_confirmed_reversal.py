"""crypto reversal: volume-confirmed one-bar close reversal."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_reversal",
    "nickname": "Volume-Confirmed One-Bar Reversal",
    "theme": ["reversal", "volume"],
    "formula_latex": r"-\frac{\Delta C_t}{C_{t-1}}\times \mathrm{rank}_{cs}\left(\frac{V_t}{\mathrm{MA}_{20}(V)_t}\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 21,
    "notes": "Negative one-bar close return multiplied by cross-sectional abnormal-volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    ret_1 = safe_div(delta(close, 1), close.shift(1))
    vol_ratio = safe_div(volume, ts_mean(volume, 20))

    factor = -ret_1 * rank(vol_ratio)
    return factor.reindex(index=close.index, columns=close.columns)