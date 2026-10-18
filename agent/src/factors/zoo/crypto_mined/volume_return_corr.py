"""crypto VOLUME: volume-return co-movement during volume spikes."""

import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_corr, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_corr",
    "nickname": "Volume Return Co-Movement",
    "theme": ["volume"],
    "formula_latex": r"ts\_corr(\Delta \mathrm{Volume}, r_t, 12) \cdot \mathrm{decay\_linear}\left(\frac{\mathrm{Volume}}{ts\_mean(\mathrm{Volume},20)} - 1, 5\right)",
    "columns_required": ["volume", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Captures whether volume changes confirm or contradict recent returns, conditioned on abnormal volume.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-return co-movement conditioned on volume shocks."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    vol_base = ts_mean(volume, 20)
    vol_shock = safe_div(volume, vol_base) - 1.0

    ret = safe_div(close, close.shift(1)) - 1.0
    dvol = delta(volume, 1)
    co_move = ts_corr(dvol, ret, 12)

    return co_move * decay_linear(vol_shock, 5)