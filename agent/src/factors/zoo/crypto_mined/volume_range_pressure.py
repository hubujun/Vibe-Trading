"""crypto VOLUME: volume-weighted range pressure reversal."""

import pandas as pd

from src.factors.base import decay_linear, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_volume_range_pressure",
    "nickname": "Volume-Weighted Range Pressure",
    "theme": ["volume"],
    "formula_latex": r"\operatorname{decay}_{5}\left( -\operatorname{CLV}_t \cdot \left(\frac{V_t}{\operatorname{tsmean}_{20}(V)_t}-1\right) \right),\quad \operatorname{CLV}_t=\frac{(C_t-L_t)-(H_t-C_t)}{H_t-L_t}",
    "columns_required": ["close", "high", "low", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 24,
    "notes": "High values indicate weakness near the low of the bar accompanied by volume expansion, a volume-driven reversal signal.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    high = panel["high"].reindex(index=close.index, columns=close.columns).astype(float)
    low = panel["low"].reindex(index=close.index, columns=close.columns).astype(float)
    volume = panel["volume"].reindex(index=close.index, columns=close.columns).astype(float)

    clv = safe_div((close - low) - (high - close), high - low)
    vol_surprise = safe_div(volume, ts_mean(volume, 20)) - 1.0
    raw = -clv * vol_surprise
    return decay_linear(raw, 5)