"""crypto VOLUME: volume climax reversal signal."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_climax_reversal",
    "nickname": "放量反转信号",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{ts\\_rank}(V_t,30)\\times\\mathrm{ts\\_rank}(-\\Delta_3 C_t,15)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 30,
    "notes": "High relative volume multiplied by short-horizon price reversal rank.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return volume-climax reversal score aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    volume_rank = ts_rank(volume, 30)
    reversal_rank = ts_rank(-delta(close, 3), 15)
    return volume_rank * reversal_rank