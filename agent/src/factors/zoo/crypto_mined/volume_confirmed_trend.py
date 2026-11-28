"""crypto MOMENTUM: volume-confirmed price trend."""

import pandas as pd

from src.factors.base import delta, safe_div, signed_power, ts_corr

__alpha_meta__ = {
    "id": "crypto_mined_volume_confirmed_trend",
    "nickname": "量价确认趋势",
    "theme": ["momentum", "volume"],
    "formula_latex": "\\mathrm{Corr}_{10}(C,V) \\cdot \\mathrm{sgn}(r_5)\\sqrt{|r_5|}",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 10,
    "notes": "Signed 5-bar price momentum scaled by close-volume correlation over 10 bars.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    ret5 = safe_div(delta(close, 5), close.shift(5) + 1e-12)
    trend = signed_power(ret5, 0.5)

    return ts_corr(close, volume, 10) * trend