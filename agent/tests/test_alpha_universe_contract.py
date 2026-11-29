"""Fork universe contract (crypto bench supported).

Upstream (HKUDS/Vibe-Trading) ships an equity-only bench contract and asserts
that ``btc-usdt`` is rejected as single-asset. This fork routes ``btc-usdt`` /
``crypto`` to the **multi-instrument** crypto panel (``_load_crypto_panel``:
configured ``CRYPTO_SYMBOLS`` + funding_rate/OI/onchain fields), so
cross-sectional IC is well defined. See ``agent/tests/test_crypto_panel.py``
for the routing tests.

The upstream assertions are replaced here rather than deleted so the fork keeps
a contract test for its actual universe surface; the divergence is deliberate
and must be preserved across upstream syncs.
"""

from __future__ import annotations

import pytest

from src.tools import alpha_bench_tool
from src.tools.alpha_bench_tool import AlphaBenchTool
from src.tools.alpha_compare_tool import AlphaCompareTool


def test_crypto_universes_are_registered() -> None:
    # btc-usdt kept as an alias of crypto for backward compatibility.
    assert alpha_bench_tool._UNIVERSE_TAG["btc-usdt"] == "crypto"
    assert alpha_bench_tool._UNIVERSE_TAG["crypto"] == "crypto"


@pytest.mark.parametrize("tool_class", [AlphaBenchTool, AlphaCompareTool])
def test_tool_schema_describes_fork_universes(tool_class: type) -> None:
    description = tool_class.parameters["properties"]["universe"]["description"]

    # Upstream added nifty100; the fork keeps the crypto panel (btc-usdt alias).
    assert description.startswith("csi300 | sp500 | nifty100 | crypto")
