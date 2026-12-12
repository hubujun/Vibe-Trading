"""SDM artifact-store view used by the crypto autopilot.

The autopilot registers mined factors in the SDM strategy store and lets the
decay monitor retire them. Upstream retired ``src.strategy_store`` in favour of
research projects (#2518); :class:`~src.projects.artifacts.IdeaArtifacts` now
carries the write interface but not the bench/decay history reads the monitor
needs, and those live on :class:`~src.projects.store.ProjectStore`. This view
adds the three history names the autopilot calls, mirroring the test fixture in
``agent/tests/projects/ideas_fixture.py``.
"""

from __future__ import annotations

from typing import Any

from src.projects import IdeaArtifacts
from src.projects.shared import get_store as _get_project_store

__all__ = ["AutopilotSdmStore", "get_autopilot_store"]


class AutopilotSdmStore(IdeaArtifacts):
    """An :class:`IdeaArtifacts` with the bench and decay history reads spelled out."""

    def get_bench_history(
        self,
        artifact_id: str,
        *,
        limit: int = 50,
        bench_types: Any = None,
    ) -> list[Any]:
        """Return the recorded bench results for one artifact, newest first."""
        return self.store.benches(artifact_id, limit=limit, bench_types=bench_types)

    def record_decay_snapshot(self, snapshot: Any) -> Any:
        """Persist one decay snapshot for an artifact."""
        return self.store.record_decay(snapshot)

    def get_decay_history(self, artifact_id: str, *, limit: int = 20) -> list[Any]:
        """Return the recorded decay snapshots for one artifact, newest first."""
        return self.store.decay_history(artifact_id, limit=limit)


def get_autopilot_store() -> AutopilotSdmStore:
    """Return the autopilot view over the process-wide project store."""
    return AutopilotSdmStore(_get_project_store())


def _unused(_: ProjectStore) -> None:  # pragma: no cover - keeps the import meaningful
    """Document that the adapter takes a :class:`ProjectStore`."""
    return None
