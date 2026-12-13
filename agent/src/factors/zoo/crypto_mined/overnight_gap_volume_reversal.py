"""crypto REVERSAL: overnight gap reversal weighted by volume surprise."""

from __future__ import annotations

import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_overnight_gap_volume_reversal",
    "nickname": "隔夜跳空放量反转",
    "theme": ["reversal", "volume", "microstructure"],
    "formula_latex": r"\left(1-\operatorname{rank}\left(\frac{\mathrm{Open}_t-\mathrm{Close}_{t-1}}{\mathrm{Close}_{t-1}}\right)\right)\operatorname{rank}\left(\frac{\mathrm{Volume}_t}{\mathrm{ts\_mean}(\mathrm{Volume},20)}\right)",
    "columns_required": ["open", "close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Reversal score for negative overnight gaps, amplified by recent volume surprise; cross-sectional ranks avoid scale leakage.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    open_px = panel["open"].astype(float)
    volume = panel["volume"].astype(float)

    prev_close = close.shift(1)
    gap = safe_div(open_px - prev_close, prev_close)

    volume_base = ts_mean(volume, 20)
    volume_surprise = safe_div(volume, volume_base)

    return (1.0 - rank(gap)) * rank(volume_surprise)