"""crypto VOLUME: fade short-term momentum when volume is elevated."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, signed_power, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_shock_fade",
    "nickname": "放量反转",
    "theme": ["volume", "reversal"],
    "formula_latex": "\\mathrm{rank}\\!\\left(-\\mathrm{sgn}(r_{t-5,t})\\,|r_{t-5,t}|^{0.5}\\,\\cdot\\,\\mathrm{ts\\_rank}(V,\\ 20)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 22,
    "notes": "5d momentum damped by signed square root, multiplied by the 20d rank of raw volume, then negated and cross-sectionally ranked. Large volume spikes that coincide with recent gains are treated as exhaustion; recent losses on high volume are treated as capitulation.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the cross-sectional rank of volume-conditioned reversal pressure."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    mom_5 = safe_div(delta(close, 5), close.shift(5))
    damped_mom = signed_power(mom_5, 0.5)
    vol_rank = ts_rank(volume, 20)

    raw = -damped_mom * vol_rank
    return rank(raw)