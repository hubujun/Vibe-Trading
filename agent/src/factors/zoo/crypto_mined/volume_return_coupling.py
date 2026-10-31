"""crypto VOLUME: volume-return coupling score."""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, rank, safe_div, ts_corr, ts_mean, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_coupling",
    "nickname": "Volume-return coupling",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}\\left(\\mathrm{ts\\_mean}\\left(\\mathrm{ts\\_corr}(\\Delta C_t,V_t/\\bar{V}_{20},10)\\cdot(\\mathrm{ts\\_rank}(V_t/\\bar{V}_{20},20)-0.5),5\\right)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 30,
    "notes": "Short-window correlation between returns and relative volume, amplified when volume is unusually high.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a volume-return coupling score, aligned to close."""
    close = panel["close"].astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    ret = delta(close, 1)
    rel_volume = safe_div(volume, ts_mean(volume, 20))
    volume_rank = ts_rank(rel_volume, 20)
    coupling = ts_corr(ret, rel_volume, 10)
    raw = ts_mean(coupling * (volume_rank - 0.5), 5)
    return rank(raw)