"""crypto MOMENTUM/VOLUME: open gap with volume rank confirmation."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_open_gap_volume",
    "nickname": "开盘跳空量能",
    "theme": ["momentum", "volume"],
    "formula_latex": r"\frac{O_t-C_{t-1}}{C_{t-1}}\times\mathrm{ts\_rank}(V,20)",
    "columns_required": ["open", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 2,
    "min_warmup_bars": 21,
    "notes": "Open-to-prior-close gap confirmed by volume timing rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return open gap multiplied by volume timing rank."""
    open_px = panel["open"].astype(float)
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)
    prev_close = close.shift(1)
    gap = safe_div(open_px - prev_close, prev_close)
    vol_rank = ts_rank(volume, 20)
    return gap * vol_rank