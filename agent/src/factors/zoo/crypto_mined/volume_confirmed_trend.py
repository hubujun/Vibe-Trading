"""crypto VOLUME: volume-confirmed medium-horizon trend."""

from __future__ import annotations

import pandas as pd

from src.factors.base import decay_linear, delta, signed_power, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_trend",
    "nickname": "量能确认趋势",
    "theme": ["volume"],
    "formula_latex": r"\mathrm{decay}_3\left(\mathrm{tsrank}_{20}(V)^2\cdot(\mathrm{tsrank}_{20}(\Delta_5 C)-0.5)\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 3,
    "min_warmup_bars": 27,
    "notes": "Medium-horizon price trend rank centered around zero and amplified by squared volume rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-amplified trend rank signal, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    vol_rank = ts_rank(volume, 20)
    trend_rank = ts_rank(delta(close, 5), 20)
    signal = signed_power(vol_rank, 2.0) * (trend_rank - 0.5)
    return decay_linear(signal, 3)