"""Permanent run-history deletion coordinated across SQLite and workspaces."""

from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from eeg_agent.domain import RunStatus
from eeg_agent.storage import NotFoundError, Repository, StateConflictError
from eeg_agent.workspace import WorkspaceManager


@dataclass(frozen=True, slots=True)
class RunDeletionResult:
    deleted_run_ids: list[str]
    deleted_count: int
    reclaimed_bytes: int
    warnings: list[str]


class RunDeletionService:
    """Deep deletion boundary with crash recovery for staged run directories."""

    def __init__(self, repository: Repository, workspace: WorkspaceManager) -> None:
        self._repository = repository
        self._workspace = workspace
        self._trash_dir = workspace.runs_dir / ".trash"

    async def recover_staged_deletions(self) -> None:
        """Restore pre-commit staging or finish post-commit cleanup after a crash."""

        if not self._trash_dir.is_dir():
            return
        for staged in list(self._trash_dir.iterdir()):
            if not staged.name.endswith(".trash"):
                continue
            run_id = staged.name.split(".", 1)[0]
            try:
                await self._repository.get_run(run_id)
            except NotFoundError:
                await asyncio.to_thread(_remove_path, staged)
                continue
            destination = self._workspace.run_dir(run_id)
            if destination.exists():
                await asyncio.to_thread(_remove_path, staged)
            else:
                os.replace(staged, destination)

    async def delete(
        self,
        run_ids: list[str] | None,
        *,
        active_task_ids: set[str],
    ) -> RunDeletionResult:
        runs = await self._repository.list_runs()
        by_id = {run.run_id: run for run in runs}
        targets = list(by_id) if run_ids is None else list(dict.fromkeys(run_ids))
        if run_ids is not None:
            missing = [run_id for run_id in targets if run_id not in by_id]
            if missing:
                raise NotFoundError(f"Runs not found: {', '.join(missing)}")
        active = [
            run_id
            for run_id in targets
            if run_id in active_task_ids
            or by_id[run_id].status in {RunStatus.QUEUED, RunStatus.RUNNING}
        ]
        if active:
            raise StateConflictError(f"Active runs cannot be deleted: {', '.join(active)}")
        if not targets:
            return RunDeletionResult([], 0, 0, [])

        self._trash_dir.mkdir(parents=True, exist_ok=True)
        staged: dict[str, tuple[Path, Path]] = {}
        reclaimed_bytes = 0
        try:
            for run_id in targets:
                source = self._workspace.run_dir(run_id)
                if not source.exists():
                    continue
                reclaimed_bytes += await asyncio.to_thread(_tree_size, source)
                destination = self._trash_dir / f"{run_id}.{uuid4().hex}.trash"
                os.replace(source, destination)
                staged[run_id] = (source, destination)
            await self._repository.delete_runs(targets)
        except Exception:
            for source, destination in reversed(list(staged.values())):
                if destination.exists() and not source.exists():
                    os.replace(destination, source)
            raise

        warnings: list[str] = []
        for run_id, (_, destination) in staged.items():
            try:
                await asyncio.to_thread(_remove_path, destination)
            except OSError:
                warnings.append(
                    f"Run {run_id} was deleted, but staged files require startup cleanup."
                )
        return RunDeletionResult(targets, len(targets), reclaimed_bytes, warnings)


def _tree_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for name in files:
            candidate = Path(root) / name
            try:
                total += candidate.lstat().st_size
            except FileNotFoundError:
                continue
    return total


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
