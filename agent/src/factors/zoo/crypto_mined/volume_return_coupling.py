"""crypto VOLUME: volume-return coupling exhaustion."""

import pandas as pd

from src.factors.base import delta, safe_div, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_return_coupling",
    "nickname": "量价耦合衰竭",
    "theme": ["volume"],
    "formula_latex": r"-\mathrm{ts\_rank}\left(\mathrm{ts\_corr}\left(\frac{\Delta C}{C_{t-1}},\frac{\Delta V}{V_{t-1}},20\right),60\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 10,
    "min_warmup_bars": 80,
    "notes": "Negative rolling rank of the 20-bar correlation between daily return and daily volume change; flags volume-price coupling exhaustion.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return negative rolling rank of return-volume change correlation."""
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret1 = safe_div(delta(close, 1), close.shift(1))
    vol_change = safe_div(delta(volume, 1), volume.shift(1))
    coupling = ts_corr(ret1, vol_change, 20)
    return -ts_rank(coupling, 60)