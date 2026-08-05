"""Atomic publication of immutable run artifacts."""

from __future__ import annotations

import asyncio
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from eeg_agent.domain import Artifact
from eeg_agent.domain.models import utc_now
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


@dataclass(frozen=True, slots=True)
class ArtifactPublication:
    source: Path
    name: str
    artifact_type: str
    description: str


class ArtifactPublisher:
    """Publish a validated file bundle without overwriting or partial registration."""

    def __init__(self, repository: Repository, workspace: WorkspaceManager) -> None:
        self.repository = repository
        self.workspace = workspace

    async def publish(
        self,
        *,
        run_id: str,
        step_id: str | None,
        entries: list[ArtifactPublication],
    ) -> list[Artifact]:
        if not entries:
            raise WorkspaceError("At least one artifact publication is required")
        if len({entry.name for entry in entries}) != len(entries):
            raise WorkspaceError("Artifact publication names must be unique")

        prepared: list[tuple[ArtifactPublication, Path, Path]] = []
        for entry in entries:
            source = entry.source.resolve()
            if not source.is_file() or source.is_symlink():
                raise WorkspaceError(f"Artifact source is missing or unsafe: {entry.name}")
            target = self.workspace.artifact_path(run_id, entry.name)
            if target.exists():
                raise WorkspaceError(f"Artifact already exists: {entry.name}")
            prepared.append((entry, target, source))

        now = utc_now()
        artifacts: list[Artifact] = []
        published: list[Path] = []
        try:
            for entry, target, source in prepared:
                size, sha256 = await asyncio.to_thread(self._copy_exclusive, source, target)
                published.append(target)
                source_size, source_sha256 = await asyncio.to_thread(self._hash_file, source)
                if source_size != size or source_sha256 != sha256:
                    raise WorkspaceError(f"Artifact changed while publishing: {entry.name}")
                artifacts.append(
                    Artifact(
                        artifact_id=f"artifact_{uuid4().hex}",
                        run_id=run_id,
                        artifact_type=entry.artifact_type,
                        relative_path=f"artifacts/{target.name}",
                        created_by_step=step_id,
                        description=entry.description,
                        size_bytes=size,
                        sha256=sha256,
                        created_at=now,
                    )
                )
            await self.repository.add_artifacts(artifacts)
        except Exception:
            for target in published:
                await asyncio.to_thread(target.unlink, missing_ok=True)
            raise
        return artifacts

    @staticmethod
    def _copy_exclusive(source: Path, target: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        binary_flag = getattr(os, "O_BINARY", 0)
        source_descriptor = os.open(source, os.O_RDONLY | binary_flag)
        try:
            target_descriptor = os.open(
                target,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | binary_flag,
                0o600,
            )
            try:
                while chunk := os.read(source_descriptor, 1024 * 1024):
                    size += len(chunk)
                    digest.update(chunk)
                    view = memoryview(chunk)
                    while view:
                        written = os.write(target_descriptor, view)
                        if written <= 0:
                            raise OSError("Artifact publication write made no progress")
                        view = view[written:]
                os.fsync(target_descriptor)
            finally:
                os.close(target_descriptor)
        finally:
            os.close(source_descriptor)
        return size, digest.hexdigest()

    @staticmethod
    def _hash_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()
