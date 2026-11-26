"""crypto VOLUME: volume-confirmed short-term reversal."""

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_reversal",
    "nickname": "量能确认反转",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{rank}\left(\frac{\Delta_5 C}{C_{t-5}}\right)\cdot \mathrm{rank}\left(\frac{\mathrm{ts\_mean}(V,5)}{\mathrm{ts\_mean}(V,20)}\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Short-term reversal signal strengthened when recent volume is elevated relative to its 20-bar average.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative 5-bar return rank times 5/20 volume ratio rank."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret5 = safe_div(delta(close, 5), close.shift(5))
    vol_ratio = safe_div(ts_mean(volume, 5), ts_mean(volume, 20))
    return -rank(ret5) * rank(vol_ratio)