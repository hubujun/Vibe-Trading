"""Crypto bench universe (fork-local): OKX multi-asset OHLCV + funding + OI + Dune.

Upstream files ``btc-usdt`` as a single-asset placeholder that only exists so a
request naming it can be rejected. This fork needs a real cross-section: the
crypto factor zoo (``crypto_mined``, ``crypto``) is scored with cross-sectional
IC over a multi-instrument panel, and several factors additionally require the
``funding_rate`` / ``oi`` / ``onchain:*`` columns produced here.

So this module registers a separate ``crypto`` universe whose loader is the
fork's multi-symbol OKX panel builder. It is the same code that used to live
inline in ``src.tools.alpha_bench_tool`` — moved here so the registry stays the
single table every surface reads (tool, REST, CLI, bench and compare runners).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import pandas as pd

from src.factors.universes._panel import retry as _retry
from src.factors.universes._panel import wide_from_fetched
from src.factors.universes.spec import BenchUniverse

logger = logging.getLogger(__name__)

#: Panel key holding the cache schema version. When the column set of the
#: loader changes, bump :data:`PANEL_SCHEMA_VERSION`; stale pickles are then
#: refetched instead of silently starving factors of the new columns (LAO-45).
PANEL_SCHEMA_KEY = "_panel_schema_v"
PANEL_SCHEMA_VERSION = 2  # v1: OHLCV only; v2: +funding_rate, +oi, +onchain:*

# Default crypto symbol list for multi-asset cross-sectional IC. Override with
# the ``CRYPTO_SYMBOLS`` environment variable (comma-separated OKX instIds,
# e.g. ``BTC-USDT,ETH-USDT,SOL-USDT``).
CRYPTO_SYMBOLS_DEFAULT = [
    "BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT",
    "XRP-USDT", "DOGE-USDT", "ADA-USDT", "AVAX-USDT",
]

#: Whether the "DUNE_API_KEY missing" guidance was already logged this process.
_dune_key_warned = False


def warn_dune_key_missing_once() -> None:
    """Emit a user-visible warning when DUNE_API_KEY is not configured.

    Prints guidance once per process lifetime (first-call only); subsequent
    calls are silent to avoid noise on repeated panel loads.
    """
    global _dune_key_warned
    if _dune_key_warned:
        return
    _dune_key_warned = True

    msg = (
        "⚠️  Dune Analytics 链上数据不可用 — 缺少 DUNE_API_KEY 环境变量\n"
        "\n"
        "   链上因子（MVRV / NVT / Exchange Netflow / Active Addresses）将跳过。\n"
        "   如需启用，请按以下步骤获取 Dune API Key：\n"
        "\n"
        "   1. 注册 Dune 账号 → https://dune.com\n"
        "   2. 进入 Settings → API → 创建 API Key\n"
        "      直达链接: https://dune.com/settings/api\n"
        "   3. 设置环境变量:\n"
        "\n"
        "         export DUNE_API_KEY=\"你的密钥\"\n"
        "\n"
        "   参考文档: https://docs.dune.com/api-reference/\n"
    )
    logger.warning(msg)


def crypto_symbols() -> list[str]:
    """Return the crypto symbol list from env or the built-in default.

    Returns:
        OKX instIds, ``CRYPTO_SYMBOLS`` taking precedence when set.
    """
    env_val = os.getenv("CRYPTO_SYMBOLS", "").strip()
    if env_val:
        return [s.strip() for s in env_val.split(",") if s.strip()]
    return list(CRYPTO_SYMBOLS_DEFAULT)


def _wide_from_single_column(
    fetched: dict[str, pd.DataFrame], column: str
) -> pd.DataFrame | None:
    """Stack per-code single-column frames into a wide DataFrame.

    Args:
        fetched: ``{code: frame}`` keyed by instrument.
        column: The column to lift out of each frame.

    Returns:
        A wide float frame over the union of dates, or ``None`` when empty.
    """
    if not fetched:
        return None
    all_dates = sorted(set().union(*(df.index for df in fetched.values())))
    if not all_dates:
        return None
    all_codes = sorted(fetched.keys())
    date_index = pd.DatetimeIndex(all_dates)
    present = {}
    for code, df in fetched.items():
        if column in df.columns:
            present[code] = df[column]
    if not present:
        return None
    wide = pd.concat(present, axis=1)
    wide = wide.reindex(index=date_index, columns=all_codes)
    return wide.astype(float)


def _load_oi_with_fallback(
    okx: Any, codes: list[str], start: str, end: str
) -> pd.DataFrame | None:
    """Load an open-interest panel, preferring CCXT history over a snapshot.

    Strategy:
    1. Try ``fetch_open_interest_history()`` (CCXT, ~30d historical daily OI).
    2. If that succeeds, also fetch the current snapshot and fill any dates
       beyond the history range with the latest snapshot value.
    3. If history fails entirely for a symbol, do NOT include the symbol at
       all — a single snapshot forward-filled over the full range produces an
       all-zero IC series that silently degrades signal quality (LAO-47).

    Args:
        okx: OKX loader exposing ``fetch_open_interest*``.
        codes: Instrument ids.
        start: Period start.
        end: Period end.

    Returns:
        Wide ``oi`` frame, or ``None`` when nothing usable loaded.
    """
    oi_history: dict[str, pd.DataFrame] = {}
    try:
        oi_history = okx.fetch_open_interest_history(codes, start, end)
    except Exception as exc:  # noqa: BLE001 — provider boundary
        logger.debug("OI history fetch via CCXT failed: %s — falling back to snapshot", exc)

    oi_snapshot: dict[str, pd.DataFrame] = {}
    try:
        oi_snapshot = okx.fetch_open_interest(codes, start, end)
    except Exception as exc:  # noqa: BLE001 — provider boundary
        logger.debug("OI snapshot fetch failed: %s", exc)

    if not oi_history and not oi_snapshot:
        return None

    end_dt = pd.Timestamp(end)
    merged: dict[str, pd.DataFrame] = {}

    for code in codes:
        hist_df = oi_history.get(code)
        snap_df = oi_snapshot.get(code)

        if hist_df is not None and not hist_df.empty:
            if snap_df is not None and not snap_df.empty:
                latest_oi = snap_df["oi"].iloc[-1] if "oi" in snap_df.columns else None
                if latest_oi is not None:
                    last_hist_date = hist_df.index.max()
                    gap_dates = pd.date_range(
                        last_hist_date + pd.Timedelta(days=1), end_dt, freq="D"
                    )
                    if len(gap_dates) > 0:
                        gap_df = pd.DataFrame(
                            {"oi": float(latest_oi), "oi_timestamp": gap_dates},
                            index=gap_dates,
                        )
                        gap_df.index.name = "trade_date"
                        hist_df = pd.concat([hist_df, gap_df])
                        hist_df = hist_df[~hist_df.index.duplicated(keep="first")].sort_index()
            merged[code] = hist_df
        # NOTE: snapshot-only symbols are intentionally skipped — see LAO-47.

    if not merged:
        return None
    return _wide_from_single_column(merged, "oi")


def load_panel(start: str, end: str) -> dict[str, Any]:
    """Multi-instrument crypto OHLCV + funding rate + OI + on-chain panel via OKX.

    Loads the configured symbol list (``CRYPTO_SYMBOLS`` env var or the 8-symbol
    default) and returns wide panels keyed by field
    (open/high/low/close/volume/vwap), attaching ``funding_rate`` and ``oi``
    from the OKX loader and ``onchain:*`` metrics from Dune when available.

    Args:
        start: Period start (``YYYY-MM-DD``).
        end: Period end (``YYYY-MM-DD``).

    Returns:
        The panel dict, including non-DataFrame values such as
        ``_panel_schema_v`` (int, cache invalidation) and ``_meta``.
    """
    from backtest.loaders.okx import DataLoader as OkxLoader
    from backtest.loaders.registry import resolve_loader

    codes = crypto_symbols()
    loader = resolve_loader("crypto")
    fetched = _retry(lambda: loader.fetch(codes, start, end)) or {}
    panel = wide_from_fetched(fetched, include_amount=True)
    if all(k in panel for k in ("open", "high", "low", "close")):
        panel["vwap"] = (panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4.0
    panel["_meta"] = {
        "universe": "crypto",
        "price_source": getattr(loader, "name", None) or "crypto",
        "requested_instruments": len(codes),
        "fetched_instruments": len(fetched),
    }

    # --- Attach funding_rate and oi from OKX ---
    try:
        okx = OkxLoader()
        fr_data = okx.fetch_funding_rate(codes, start, end)
        if fr_data:
            fr_panel = _wide_from_single_column(fr_data, "funding_rate")
            if fr_panel is not None and not fr_panel.empty:
                panel["funding_rate"] = fr_panel
        oi_panel = _load_oi_with_fallback(okx, codes, start, end)
        if oi_panel is not None and not oi_panel.empty:
            panel["oi"] = oi_panel
    except Exception as exc:  # noqa: BLE001 — provider boundary
        logger.warning("failed to attach funding_rate / oi to crypto panel: %s", exc)

    # --- Attach onchain:* metrics from Dune (ADR-002 Phase 2) ---
    try:
        # Ensure .env is loaded so DUNE_API_KEY is available in os.environ:
        # bench runners and scripts may not walk the full server startup path.
        try:
            from src.providers.settings import _ensure_dotenv as _load_dotenv

            _load_dotenv()
        except Exception:
            pass  # best-effort — fall back to whatever os.environ already has

        from backtest.loaders.dune_loader import DuneLoader

        dune = DuneLoader()
        if dune.is_available():
            onchain_metrics = ["mvrv", "exchange_netflow", "active_addresses", "nvt"]
            for metric in onchain_metrics:
                try:
                    frame = dune.fetch_metric(metric, codes, start, end)
                    if frame is not None and not frame.empty:
                        panel[f"onchain:{metric}"] = frame
                except Exception as exc:  # noqa: BLE001 — provider boundary
                    logger.warning(
                        "failed to attach onchain metric %s to crypto panel: %s",
                        metric, exc,
                    )
        else:
            warn_dune_key_missing_once()
    except Exception as exc:  # noqa: BLE001 — provider boundary
        logger.warning("failed to attach onchain metrics to crypto panel: %s", exc)

    # Only mark v2 when at least one extended field actually loaded: a panel
    # cached as v2 while every extended source failed would keep starving those
    # factors forever (LAO-45).
    has_extended = (
        "funding_rate" in panel
        or "oi" in panel
        or any(k.startswith("onchain:") for k in panel)
    )
    panel[PANEL_SCHEMA_KEY] = PANEL_SCHEMA_VERSION if has_extended else 1
    return panel


def cache_is_fresh(panel: dict[str, Any]) -> bool:
    """Return whether a cached crypto panel still carries the current schema.

    Args:
        panel: A panel read back from the pickle cache.

    Returns:
        True when the cached schema version is current, so the cache can be
        reused; False forces a refetch.
    """
    return int(panel.get(PANEL_SCHEMA_KEY, 0) or 0) >= PANEL_SCHEMA_VERSION


UNIVERSE = BenchUniverse(
    key="crypto",
    label="Crypto (OKX multi-asset)",
    metadata_tag="crypto",
    readiness=lambda: {"ready": True, "reason": "public_data"},
    load=load_panel,
    cache_validator=cache_is_fresh,
)
