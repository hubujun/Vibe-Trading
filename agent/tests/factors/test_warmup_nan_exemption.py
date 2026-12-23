"""Warmup-prefix NaN exemption for Registry._validate_output.

Causal replay (``backtest.signal_timing.causal_daily_signals``) calls
``generate()`` on expanding history floors. Early floors are shorter than the
alpha's declared ``min_warmup_bars``, so a correct alpha is legitimately 100%
NaN there. The NaN gate must not reject such windows; the post-warmup body
still obeys the strict 95% threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.factors.registry import Registry, RegistryError


def _panel(rows: int) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2026-01-01", periods=rows, freq="D")
    close = pd.DataFrame({"A": np.arange(rows, dtype=float) + 1.0}, index=idx)
    return {"close": close}


def test_window_inside_warmup_is_passed_through() -> None:
    panel = _panel(10)
    out = pd.DataFrame(np.nan, index=panel["close"].index, columns=["A"])
    # 30-bar warmup, 10-row window: everything is still burn-in.
    got = Registry._validate_output("warmup_only", out, panel, warmup_bars=30)
    assert got.isna().all().all()


def test_warmup_prefix_does_not_count_against_nan_budget() -> None:
    panel = _panel(20)
    out = pd.DataFrame(np.nan, index=panel["close"].index, columns=["A"])
    out.iloc[4:] = 1.0  # 4-row warmup prefix, 16 valid rows
    got = Registry._validate_output("warmup_prefix", out, panel, warmup_bars=5)
    assert got.iloc[4:].notna().all().all()


def test_post_warmup_all_nan_still_raises() -> None:
    panel = _panel(20)
    out = pd.DataFrame(np.nan, index=panel["close"].index, columns=["A"])
    with pytest.raises(RegistryError, match=">95% NaN"):
        Registry._validate_output("broken", out, panel, warmup_bars=5)


def test_default_warmup_keeps_old_behaviour() -> None:
    panel = _panel(20)
    out = pd.DataFrame(np.nan, index=panel["close"].index, columns=["A"])
    with pytest.raises(RegistryError, match=">95% NaN"):
        Registry._validate_output("broken_default", out, panel)
