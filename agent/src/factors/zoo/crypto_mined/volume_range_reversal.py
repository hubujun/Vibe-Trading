"""crypto REVERSAL: volume-confirmed range-position reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_reversal",
    "nickname": "量能区间反转",
    "theme": ["reversal", "volume", "microstructure"],
    "formula_latex": r"\mathrm{rank}\left(\mathrm{decay\_linear}\left(-\mathrm{rank}(\mathrm{range\_pos})-\mathrm{rank}(\mathrm{vol\_pressure})-\mathrm{rank}(\mathrm{ret}_5),3\right)\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 21,
    "notes": "Short-term reversal score using close location in daily range, volume pressure, and 5-bar return.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a cross-sectional reversal score aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    volume = panel["volume"].astype(float)

    range_pos = safe_div(close - low, high - low) - 0.5
    vol_pressure = safe_div(volume, ts_mean(volume, 20)) - 1.0
    ret5 = safe_div(close, close.shift(5)) - 1.0

    raw = -rank(range_pos) - rank(vol_pressure) - rank(ret5)
    return rank(decay_linear(raw, 3))