"""crypto VOLUME: volume-weighted short-term reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, signed_power, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_weighted_reversal",
    "nickname": "放量短期反转",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{signed\_power}\!\left(\frac{P_t}{P_{t-5}}-1,\ 0.5\right)\cdot \mathrm{ts\_rank}(V_t,\ 20)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": (
        "Five-bar reversal signal whose magnitude is compressed via signed_power(.,0.5) "
        "and scaled by the within-instrument 20-bar volume rank. High-volume moves are "
        "more prone to mean reversion, so heavier volume amplifies the reversal weight."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the volume-rank-scaled 5-bar reversal signal."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret5 = safe_div(close, close.shift(5)) - 1.0
    vol_rank = ts_rank(volume, 20)

    return -signed_power(ret5, 0.5) * vol_rank