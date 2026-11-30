import pandas as pd

from src.factors.base import rank, safe_div, ts_mean

__alpha_meta__ = {
    "id": "crypto_mined_overnight_intraday_spread",
    "nickname": "Overnight Intraday Spread",
    "theme": ["momentum", "reversal"],
    "formula_latex": r"\operatorname{mean}_5\left(\frac{O_t}{C_{t-1}}-1\right)-\operatorname{mean}_5\left(\frac{C_t}{O_t}-1\right)",
    "columns_required": ["open", "close"],
    "universe": ["crypto"],
    "frequency": ["1d"],
    "decay_horizon": 5,
    "min_warmup_bars": 6,
    "notes": "Recent overnight gap strength minus recent intraday continuation, ranked cross-sectionally.",
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    open_ = panel["open"].astype(float)
    close = panel["close"].astype(float)

    prev_close = close.shift(1)
    overnight = safe_div(open_, prev_close) - 1.0
    intraday = safe_div(close, open_) - 1.0

    spread = ts_mean(overnight, 5) - ts_mean(intraday, 5)
    return rank(spread)