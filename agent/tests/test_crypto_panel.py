"""Tests for the multi-symbol crypto panel loader (LAO-15).

Upstream keeps ``btc-usdt`` as a single-asset placeholder. The fork benchmarks
the crypto zoo on the multi-instrument panel registered as the ``crypto``
universe (:mod:`src.factors.universes.crypto`), so these tests target that
module and the registry entry rather than the old inline helpers in
``src.tools.alpha_bench_tool``.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.factors.universes import crypto as cp
from src.factors.universes import registry as universe_registry
from src.tools import alpha_bench_tool as abt


def test_crypto_symbols_default():
    """Default list must include the 8 major pairs."""
    syms = cp.crypto_symbols()
    assert len(syms) == 8
    assert "BTC-USDT" in syms
    assert "ETH-USDT" in syms
    assert "SOL-USDT" in syms
    assert "BNB-USDT" in syms
    assert "XRP-USDT" in syms
    assert "DOGE-USDT" in syms
    assert "ADA-USDT" in syms
    assert "AVAX-USDT" in syms


def test_crypto_symbols_env_override(monkeypatch):
    """CRYPTO_SYMBOLS env var should override the default list."""
    monkeypatch.setenv("CRYPTO_SYMBOLS", "BTC-USDT,ETH-USDT,DOT-USDT")
    syms = cp.crypto_symbols()
    assert syms == ["BTC-USDT", "ETH-USDT", "DOT-USDT"]


def test_crypto_symbols_env_empty_respects_default(monkeypatch):
    """Empty env var falls back to default."""
    monkeypatch.setenv("CRYPTO_SYMBOLS", "")
    syms = cp.crypto_symbols()
    assert len(syms) == 8


def test_universe_tag_crypto():
    """'crypto' and the legacy 'btc-usdt' both map to the 'crypto' tag."""
    assert universe_registry.BENCH_UNIVERSES["crypto"].metadata_tag == "crypto"
    assert universe_registry.BENCH_UNIVERSES["btc-usdt"].metadata_tag == "crypto"


def test_universe_tag_contains_all_expected_keys():
    """All expected universes are registered (upstream equity keys + fork crypto)."""
    assert set(universe_registry.BENCH_UNIVERSES) == {
        "csi300",
        "sp500",
        "nifty100",
        "crypto",
        "btc-usdt",
    }


def test_crypto_is_a_panel_universe_btc_usdt_is_not():
    """'crypto' carries a cross-section; the legacy alias stays single-asset."""
    assert "crypto" in universe_registry.panel_universe_keys()
    assert "btc-usdt" not in universe_registry.panel_universe_keys()
    assert universe_registry.BENCH_UNIVERSES["btc-usdt"].single_asset


def test_load_crypto_panel_multi_symbol(monkeypatch):
    """load_panel should fetch all configured symbols into wide frames."""
    monkeypatch.setattr(cp, "crypto_symbols", lambda: ["BTC-USDT", "ETH-USDT"])

    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    btc = pd.DataFrame(
        {"open": [100]*5, "high": [110]*5, "low": [90]*5, "close": [105]*5, "volume": [1e6]*5},
        index=idx,
    )
    eth = pd.DataFrame(
        {"open": [10]*5, "high": [11]*5, "low": [9]*5, "close": [10.5]*5, "volume": [2e6]*5},
        index=idx,
    )

    mock_loader = MagicMock()
    mock_loader.fetch.return_value = {"BTC-USDT": btc, "ETH-USDT": eth}

    monkeypatch.setattr(
        "backtest.loaders.registry.resolve_loader", lambda market: mock_loader
    )

    def _fake_retry(fn):
        return fn()
    monkeypatch.setattr(cp, "_retry", _fake_retry)

    panel = cp.load_panel("2020-01-01", "2020-01-10")

    assert "close" in panel
    assert "volume" in panel
    assert "vwap" in panel

    close_df = panel["close"]
    assert close_df.shape[1] == 2
    assert "BTC-USDT" in close_df.columns
    assert "ETH-USDT" in close_df.columns


def test_load_universe_panel_routes_crypto(monkeypatch):
    """_load_universe_panel should route 'crypto' through the registry loader."""
    fake_panel = {
        "close": pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2020-01-01"])),
    }
    called_with = []

    def fake_load(start, end):
        called_with.append((start, end))
        return fake_panel

    monkeypatch.setitem(
        universe_registry.BENCH_UNIVERSES,
        "crypto",
        dataclasses.replace(cp.UNIVERSE, load=fake_load),
    )

    result = abt._load_universe_panel("crypto", "2020-2020", use_cache=False)
    assert called_with == [("2020-01-01", "2020-12-31")]
    assert result is fake_panel


def test_load_universe_panel_rejects_btc_usdt_as_single_asset():
    """The legacy alias is rejected before any data access (upstream fielding)."""
    with pytest.raises(ValueError, match="single-asset"):
        abt._load_universe_panel("btc-usdt", "2020-2020", use_cache=False)


def test_stale_crypto_cache_is_refetched(monkeypatch, tmp_path):
    """A cached panel without the extended columns must be refetched, not reused."""
    stale = {"close": pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2020-01-01"]))}
    fresh = {
        "close": pd.DataFrame({"A": [2.0]}, index=pd.DatetimeIndex(["2020-01-01"])),
        cp.PANEL_SCHEMA_KEY: cp.PANEL_SCHEMA_VERSION,
    }
    monkeypatch.setattr(abt, "get_runtime_root", lambda: tmp_path)

    def fake_read(path):
        return stale

    def fake_write(cache_dir, cache_path, panel):
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("cached")

    monkeypatch.setattr(abt, "_read_pickle_cache", fake_read)
    monkeypatch.setattr(abt, "_write_pickle_cache", fake_write)
    monkeypatch.setitem(
        universe_registry.BENCH_UNIVERSES,
        "crypto",
        dataclasses.replace(cp.UNIVERSE, load=lambda start, end: fresh),
    )

    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "crypto_2020-01-01_2020-12-31.pkl").write_text("x")

    result = abt._load_universe_panel("crypto", "2020-2020", use_cache=True)
    assert result is fresh


def test_load_crypto_panel_dune_unavailable_logs_warning(caplog, monkeypatch):
    """When DuneLoader is unavailable (no DUNE_API_KEY), a user-visible
    warning with guidance should be logged at WARNING level."""
    import logging

    monkeypatch.setattr(cp, "crypto_symbols", lambda: ["BTC-USDT", "ETH-USDT"])

    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    btc = pd.DataFrame(
        {"open": [100] * 5, "high": [110] * 5, "low": [90] * 5,
         "close": [105] * 5, "volume": [1e6] * 5},
        index=idx,
    )
    eth = pd.DataFrame(
        {"open": [10] * 5, "high": [11] * 5, "low": [9] * 5,
         "close": [10.5] * 5, "volume": [2e6] * 5},
        index=idx,
    )

    mock_loader = MagicMock()
    mock_loader.fetch.return_value = {"BTC-USDT": btc, "ETH-USDT": eth}
    monkeypatch.setattr(
        "backtest.loaders.registry.resolve_loader", lambda market: mock_loader
    )

    def _fake_retry(fn):
        return fn()
    monkeypatch.setattr(cp, "_retry", _fake_retry)

    mock_dune = MagicMock()
    mock_dune.is_available.return_value = False
    monkeypatch.setattr(
        "backtest.loaders.dune_loader.DuneLoader", lambda: mock_dune
    )

    monkeypatch.delenv("DUNE_API_KEY", raising=False)
    monkeypatch.setattr(cp, "_dune_key_warned", False)

    caplog.set_level(logging.WARNING, logger="src.factors.universes.crypto")

    panel = cp.load_panel("2020-01-01", "2020-01-10")
    assert "close" in panel

    dune_warnings = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and "DUNE_API_KEY" in r.message
    ]
    assert len(dune_warnings) >= 1, (
        "Expected a WARNING-level log about DUNE_API_KEY guidance, "
        f"got records: {[(r.levelname, r.message) for r in caplog.records]}"
    )


def test_dune_key_warning_only_once(caplog):
    """warn_dune_key_missing_once() should warn only on the first call."""
    import logging

    caplog.set_level(logging.WARNING, logger="src.factors.universes.crypto")

    saved = cp._dune_key_warned
    cp._dune_key_warned = False

    cp.warn_dune_key_missing_once()
    assert len(caplog.records) == 1
    assert "DUNE_API_KEY" in caplog.records[0].message

    caplog.clear()
    cp.warn_dune_key_missing_once()
    assert len(caplog.records) == 0

    caplog.clear()
    cp.warn_dune_key_missing_once()
    assert len(caplog.records) == 0

    cp._dune_key_warned = saved


# ---------------------------------------------------------------------------
# Tests for _dune_api_key() graceful degradation (LAO-29)
# ---------------------------------------------------------------------------


def test_dune_api_key_returns_none_when_unset(monkeypatch):
    """_dune_api_key() returns None when DUNE_API_KEY is not set."""
    monkeypatch.delenv("DUNE_API_KEY", raising=False)
    from backtest.loaders.dune_loader import _dune_api_key
    assert _dune_api_key() is None


def test_dune_api_key_returns_none_when_empty(monkeypatch):
    """_dune_api_key() returns None when DUNE_API_KEY is empty string."""
    monkeypatch.setenv("DUNE_API_KEY", "")
    from backtest.loaders.dune_loader import _dune_api_key
    assert _dune_api_key() is None


def test_dune_api_key_returns_none_when_whitespace_only(monkeypatch):
    """_dune_api_key() returns None when DUNE_API_KEY is whitespace only."""
    monkeypatch.setenv("DUNE_API_KEY", "   ")
    from backtest.loaders.dune_loader import _dune_api_key
    assert _dune_api_key() is None


def test_dune_api_key_returns_key_when_set(monkeypatch):
    """_dune_api_key() returns the key when DUNE_API_KEY is properly set."""
    monkeypatch.setenv("DUNE_API_KEY", "test-key-123")
    from backtest.loaders.dune_loader import _dune_api_key
    assert _dune_api_key() == "test-key-123"


def test_dune_headers_raises_when_key_missing(monkeypatch):
    """_dune_headers() raises RuntimeError when DUNE_API_KEY is not set."""
    monkeypatch.delenv("DUNE_API_KEY", raising=False)
    from backtest.loaders.dune_loader import _dune_headers
    with pytest.raises(RuntimeError, match="DUNE_API_KEY not set"):
        _dune_headers()


def test_dune_loader_is_available_false_when_key_missing(monkeypatch):
    """DuneLoader.is_available() returns False when DUNE_API_KEY is missing."""
    monkeypatch.delenv("DUNE_API_KEY", raising=False)
    from backtest.loaders.dune_loader import DuneLoader
    loader = DuneLoader()
    assert loader.is_available() is False


def test_dune_loader_is_available_false_when_key_empty(monkeypatch):
    """DuneLoader.is_available() returns False when DUNE_API_KEY is empty."""
    monkeypatch.setenv("DUNE_API_KEY", "")
    from backtest.loaders.dune_loader import DuneLoader
    loader = DuneLoader()
    assert loader.is_available() is False


def test_dune_loader_is_available_true_when_key_set(monkeypatch):
    """DuneLoader.is_available() returns True when DUNE_API_KEY is configured."""
    monkeypatch.setenv("DUNE_API_KEY", "test-key-123")
    from backtest.loaders.dune_loader import DuneLoader
    loader = DuneLoader()
    assert loader.is_available() is True
