"""crypto VOLUME: volume-rank weighted return reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, delta, safe_div, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_reversal",
    "nickname": "量秩加权收益反转",
    "theme": ["volume"],
    "formula_latex": "-\\frac{\\mathrm{DecayLinear}(r_t \\cdot \\mathrm{TSRank}(V_t, m), n)}{\\mathrm{DecayLinear}(\\mathrm{TSRank}(V_t, m), n)}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 25,
    "notes": "Negative volume-weighted recent return; high-volume moves are assumed to mean-revert.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the negative volume-rank weighted recent return."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    returns = safe_div(delta(close, 1), close.shift(1))
    volume_rank = ts_rank(volume, 20)
    weighted_returns = returns * volume_rank

    num = decay_linear(weighted_returns, 5)
    den = decay_linear(volume_rank, 5)
    return -safe_div(num, den)