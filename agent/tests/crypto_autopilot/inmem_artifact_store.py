"""In-memory stand-in for the SDM artifact store used by autopilot tests.

Upstream retired ``src.strategy_store`` (research projects #2518); the real
write path is now :class:`src.projects.artifacts.IdeaArtifacts` over a
:class:`~src.projects.store.ProjectStore`, which requires an owning project per
artifact.  The autopilot tests only exercise the *contract* the decay loop
depends on (register / read / status transitions / bench + decay history), so
this fake implements that contract directly and keeps the tests free of project
plumbing.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

from src.projects.sdm_models import Artifact, ArtifactStatus

__all__ = ["InMemoryArtifactStore"]


class InMemoryArtifactStore:
    """A tiny artifact store with bench and decay history, newest first."""

    def __init__(self) -> None:
        self._artifacts: dict[str, Artifact] = {}
        self._benches: dict[str, list[Any]] = {}
        self._decays: dict[str, list[Any]] = {}

    # -- artifacts ---------------------------------------------------
    def register_artifact(self, artifact: Artifact, **_: Any) -> str:
        """Register (or refresh) one artifact."""
        existing = self._artifacts.get(artifact.id)
        if existing is not None:
            return artifact.id
        self._artifacts[artifact.id] = artifact
        return artifact.id

    def get_artifact(self, artifact_id: str) -> Artifact | None:
        """Return one artifact by id."""
        return self._artifacts.get(artifact_id)

    def update_status(
        self,
        artifact_id: str,
        status: ArtifactStatus,
        *,
        reason: str | None = None,
    ) -> Artifact | None:
        """Move an artifact's lifecycle status."""
        current = self._artifacts.get(artifact_id)
        if current is None:
            return None
        updated = replace(
            current,
            status=status,
            disabled_reason=reason if status is ArtifactStatus.DISABLED else current.disabled_reason,
        )
        self._artifacts[artifact_id] = updated
        return updated

    def list_artifacts(
        self,
        *,
        type: Any = None,
        status: Any = None,
        universe: str | None = None,
        limit: int = 100,
    ) -> list[Artifact]:
        """List artifacts newest first, optionally filtered."""
        rows = list(reversed(list(self._artifacts.values())))
        if type is not None:
            rows = [r for r in rows if r.type is type]
        if status is not None:
            rows = [r for r in rows if r.status is status]
        if universe is not None:
            rows = [r for r in rows if r.universe == universe]
        return rows[:limit]

    # -- history -----------------------------------------------------
    def record_bench(self, result: Any, **_: Any) -> int:
        """Append one bench reading."""
        rows = self._benches.setdefault(result.artifact_id, [])
        rows.append(result)
        return len(rows)

    def get_bench_history(
        self,
        artifact_id: str,
        *,
        limit: int = 50,
        bench_types: Iterable[str] | None = None,
    ) -> list[Any]:
        """Return bench readings newest first."""
        rows = list(reversed(self._benches.get(artifact_id, [])))
        if bench_types is not None:
            wanted = set(bench_types)
            rows = [r for r in rows if r.bench_type in wanted]
        return rows[:limit]

    def record_decay_snapshot(self, snapshot: Any) -> int:
        """Append one decay snapshot."""
        rows = self._decays.setdefault(snapshot.artifact_id, [])
        rows.append(snapshot)
        return len(rows)

    def get_decay_history(self, artifact_id: str, *, limit: int = 20) -> list[Any]:
        """Return decay snapshots newest first."""
        return list(reversed(self._decays.get(artifact_id, [])))[:limit]
