"""crypto VOLUME/REVERSAL: signed volume imbalance reversal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_imbalance_reversal",
    "nickname": "成交失衡反转",
    "theme": ["volume", "reversal"],
    "formula_latex": "-\\mathrm{decay}_5\\!\\left(\\frac{\\mathrm{mean}_{10}(\\mathrm{sgn}(c-o)\\,v)}{\\mathrm{mean}_{10}(v)}\\right)",
    "columns_required": ["close", "open", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 15,
    "notes": "Body-signed volume normalised by average volume and decay-smoothed; negated to express the crowd-imbalance reversal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negated decay-smoothed signed-volume imbalance."""
    close = panel["close"].astype(float)
    open_ = panel["open"].astype(float)
    volume = panel["volume"].astype(float)

    body = close - open_
    signed_vol = np.sign(body) * volume

    num = ts_mean(signed_vol, 10)
    den = ts_mean(volume, 10)
    imbalance = safe_div(num, den)
    return -decay_linear(imbalance, 5)