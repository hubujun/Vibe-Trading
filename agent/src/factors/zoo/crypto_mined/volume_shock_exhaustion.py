"""crypto VOLUME: range-volume shock exhaustion reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_shock_exhaustion",
    "nickname": "量能冲击衰竭反转",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{Decay}_5\left(\frac{\Delta C}{C_{-1}}\cdot\frac{H-L}{C}\cdot(\mathrm{ts\_rank}(V,20)-0.5)\right)",
    "columns_required": ["high", "low", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Daily return multiplied by intraday range and recent volume rank, then negated to capture volume shock exhaustion.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a range- and volume-weighted daily reversal signal."""
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    rng = safe_div(high - low, close)
    vol_rank = ts_rank(volume, 20) - 0.5
    raw = -ret * rng * vol_rank
    return decay_linear(raw, 5)