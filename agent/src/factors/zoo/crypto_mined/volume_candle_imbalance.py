"""crypto VOLUME: volume-weighted candle body imbalance."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_candle_imbalance",
    "nickname": "量能K线实体失衡",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{Decay}_5\left(\frac{V_t}{\mathrm{mean}_{20}(V)}\cdot\frac{C_t-O_t}{H_t-L_t}\right)",
    "columns_required": ["open", "high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Volume-scaled candle body position; positive when abnormal volume accompanies bullish closes and negative for bearish closes.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    rel_vol = safe_div(volume, ts_mean(volume, 20))
    body_pos = safe_div(close - open_, high - low)
    signal = rel_vol * body_pos
    return decay_linear(signal, 5)