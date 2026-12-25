"""crypto REVERSAL: illiquidity-weighted short-term reversal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delta, rank, safe_div, scale, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_illiquidity_reversal",
    "nickname": "非流动性反转",
    "theme": ["reversal", "liquidity"],
    "formula_latex": "-\\frac{\\Delta_5(close)}{close} \\cdot \\text{rank}(\\text{Amihud}_{20})",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 21,
    "notes": "Short-term reversal weighted by Amihud-style illiquidity; stronger expected reversal for illiquid names after large drop.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret_1 = safe_div(delta(close, 1), close + 1e-12)
    amihud = safe_div(ret_1.abs(), volume + 1e-12)
    illiq = rank(ts_mean(amihud, 20))

    ret_5 = safe_div(delta(close, 5), close + 1e-12)
    return scale(-ret_5 * illiq)