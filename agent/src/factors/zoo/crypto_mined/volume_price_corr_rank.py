import pandas as pd

from src.factors.base import delta, rank, ts_corr, ts_rank

__alpha_meta__ = {
    "id": "crypto_mined_volume_price_corr_rank",
    "nickname": "量价相关性排名",
    "theme": ["volume"],
    "formula_latex": "\\mathrm{rank}_{CS}\\left(\\mathrm{ts\\_corr}(\\Delta close_t, volume_t, 20) \\cdot \\mathrm{ts\\_rank}(volume_t, 20)\\right)",
    "columns_required": ["close", "volume"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 20,
    "notes": "Rolling correlation between daily price change and volume, scaled by recent volume rank; captures volume-confirmed directional pressure.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = panel["close"].astype(float)
    volume = panel["volume"].astype(float)

    price_change = delta(close, 1)
    corr = ts_corr(price_change, volume, 20)
    vol_rank = ts_rank(volume, 20)
    raw = corr * vol_rank
    return rank(raw)