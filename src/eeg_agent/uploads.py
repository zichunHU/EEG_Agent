"""Streaming run-scoped upload service with quotas and content hashing."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import ClassVar, Protocol
from uuid import uuid4

from eeg_agent.domain import RunStatus, UploadedFile
from eeg_agent.domain.models import utc_now
from eeg_agent.storage import Repository, StateConflictError
from eeg_agent.workspace import ALLOWED_UPLOAD_EXTENSIONS, WorkspaceManager


class UploadSource(Protocol):
    filename: str | None
    content_type: str | None

    async def read(self, size: int = -1) -> bytes:
        """Read the next upload chunk."""


class UploadLimitError(ValueError):
    pass


class UploadService:
    _chunk_size = 1_048_576
    _allowed_states: ClassVar[set[RunStatus]] = {
        RunStatus.CREATED,
        RunStatus.INTERRUPTED,
        RunStatus.NEED_PERMISSION,
        RunStatus.NEED_USER_INPUT,
    }

    def __init__(
        self,
        *,
        repository: Repository,
        workspace: WorkspaceManager,
        max_file_bytes: int,
        max_run_bytes: int,
    ) -> None:
        self.repository = repository
        self.workspace = workspace
        self.max_file_bytes = max_file_bytes
        self.max_run_bytes = max_run_bytes

    async def save(self, run_id: str, source: UploadSource) -> UploadedFile:
        run = await self.repository.get_run(run_id)
        if run.status not in self._allowed_states:
            raise StateConflictError(f"Uploads are not allowed while run is {run.status}")
        filename = self.workspace.validate_filename(
            source.filename or "",
            allowed_extensions=ALLOWED_UPLOAD_EXTENSIONS,
        )
        existing = await self.repository.list_uploaded_files(run_id)
        if any(item.original_name.casefold() == filename.casefold() for item in existing):
            raise StateConflictError(f"File already exists in run: {filename}")

        current_total = await self.repository.total_upload_bytes(run_id)
        destination = self.workspace.upload_path(run_id, filename)
        if destination.exists():
            raise StateConflictError(f"File already exists in workspace: {filename}")
        temp_path = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
        digest = hashlib.sha256()
        size = 0

        try:
            with temp_path.open("xb") as handle:
                while chunk := await source.read(self._chunk_size):
                    size += len(chunk)
                    if size > self.max_file_bytes:
                        raise UploadLimitError(
                            f"File exceeds maximum size of {self.max_file_bytes} bytes"
                        )
                    if current_total + size > self.max_run_bytes:
                        raise UploadLimitError(
                            f"Run uploads exceed maximum size of {self.max_run_bytes} bytes"
                        )
                    digest.update(chunk)
                    await asyncio.to_thread(handle.write, chunk)
            await asyncio.to_thread(temp_path.replace, destination)
            uploaded = UploadedFile(
                file_id=f"file_{uuid4().hex}",
                run_id=run_id,
                original_name=filename,
                relative_path=f"uploads/{filename}",
                size_bytes=size,
                sha256=digest.hexdigest(),
                media_type=source.content_type,
                created_at=utc_now(),
            )
            await self.repository.add_uploaded_file(uploaded)
            return uploaded
        except Exception:
            await asyncio.to_thread(self._remove_if_present, temp_path)
            await asyncio.to_thread(self._remove_if_present, destination)
            raise

    @staticmethod
    def _remove_if_present(path: Path) -> None:
        path.unlink(missing_ok=True)
