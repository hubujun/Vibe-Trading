"""crypto VOLUME: shift in short-horizon vs long-horizon volume-return coupling."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_coupling_shift",
    "nickname": "量价耦合位移",
    "theme": ["volume"],
    "formula_latex": (
        "\\rho_{10}\\!\\left(r_t,\\,\\frac{\\Delta v_t}{v_{t-1}}\\right)"
        " - \\rho_{30}\\!\\left(r_t,\\,\\frac{\\Delta v_t}{v_{t-1}}\\right)"
    ),
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 32,
    "notes": (
        "Rolling Pearson correlation between simple returns and relative volume "
        "change, measured on a fast (10) and a slow (30) window. The difference "
        "isolates regimes where flow-return coupling has just re-coupled or "
        "decoupled relative to its own baseline, i.e. a rotation in who is "
        "trading rather than a raw volume spike. NaN until both windows are "
        "populated; volume denominators guarded by epsilon so no infinities "
        "are produced."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return fast minus slow volume-return correlation, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret = safe_div(delta(close, 1), close.shift(1))
    dvol = safe_div(delta(volume, 1), volume.shift(1) + 1e-12)

    fast = ts_corr(ret, dvol, 10)
    slow = ts_corr(ret, dvol, 30)
    return fast - slow