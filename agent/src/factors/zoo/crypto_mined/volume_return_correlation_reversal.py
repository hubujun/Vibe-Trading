"""crypto VOLUME/MICROSTRUCTURE: volume-return correlation reversal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_correlation_reversal",
    "nickname": "量价相关反转",
    "theme": ["volume", "microstructure"],
    "formula_latex": "-\\mathrm{rank}\\left(\\mathrm{ts\\_rank}\\left(\\mathrm{corr}(volume,\\frac{\\Delta_1 close}{close},10),20\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 30,
    "notes": "Fades instruments whose volume has been persistently correlated with same-period returns.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute cross-sectional reversal of recent volume-return correlation."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    returns = safe_div(delta(close, 1), close)
    volume_return_corr = ts_corr(volume, returns, 10)
    corr_rank = ts_rank(volume_return_corr, 20)

    return -rank(corr_rank)