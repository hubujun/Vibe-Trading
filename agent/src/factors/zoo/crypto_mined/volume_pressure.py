"""crypto VOLUME: volume-weighted intraday close location pressure."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, rank, safe_div

__alpha_meta__ = {
    "id": "crypto_mined_volume_pressure",
    "nickname": "量价压力",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{DecayLinear}_5\\left(\\frac{2P_t-H_t-L_t}{H_t-L_t}\\cdot(\\mathrm{Rank}(V_t)-0.5)\\right)",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": "Close location within the daily range, multiplied by relative volume rank and linearly decayed over five bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    close_location = safe_div((close - low) - (high - close), high - low)
    relative_volume = rank(volume) - 0.5
    pressured = close_location * relative_volume
    return decay_linear(pressured, 5)