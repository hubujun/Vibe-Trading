"""crypto VOLUME: volume-weighted close location within the high-low range."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, safe_div

__alpha_meta__ = {
    "id": "crypto_mined_volume_close_location",
    "nickname": "Volume-weighted close location",
    "theme": ["volume"],
    "formula_latex": "\\frac{\\mathrm{DecayLinear}(\\mathrm{Volume}_t \\cdot \\mathrm{CLV}_t, 5)}{\\mathrm{DecayLinear}(\\mathrm{Volume}_t, 5)},\\quad \\mathrm{CLV}_t=\\frac{2\\mathrm{Close}_t-\\mathrm{High}_t-\\mathrm{Low}_t}{\\mathrm{High}_t-\\mathrm{Low}_t}",
    "columns_required": ["volume", "high", "low", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 5,
    "notes": "Volume-weighted average close location inside the high-low range over a 5-bar linear decay. Positive values indicate volume concentrated near highs.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-weighted close location aligned to close."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float).reindex(index=close.index, columns=close.columns)
    low = panel["low"].astype(float).reindex(index=close.index, columns=close.columns)
    volume = panel["volume"].astype(float).reindex(index=close.index, columns=close.columns)

    clv = safe_div(2.0 * close - high - low, high - low)
    numerator = decay_linear(volume * clv, 5)
    denominator = decay_linear(volume, 5)
    return safe_div(numerator, denominator)