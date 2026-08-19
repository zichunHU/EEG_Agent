from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from conftest import create_run
from eeg_agent.api.schemas import RunDeleteRequest
from eeg_agent.domain import RunGoal, RunStatus
from eeg_agent.history import RunDeletionService
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceManager


@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "selected", "run_ids": []},
        {"mode": "selected", "run_ids": ["run_1"], "confirmation": "清空全部"},
        {"mode": "all", "run_ids": ["run_1"], "confirmation": "清空全部"},
        {"mode": "all", "confirmation": "wrong"},
    ],
)
def test_history_delete_request_rejects_inconsistent_modes(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RunDeleteRequest.model_validate(payload)


def test_selected_and_all_history_deletion_remove_database_and_files(
    client: TestClient,
) -> None:
    first = create_run(client)["run"]["run_id"]
    second = create_run(client)["run"]["run_id"]
    uploaded = client.post(
        f"/api/runs/{first}/uploads",
        files={"files": ("notes.txt", b"history payload", "text/plain")},
    )
    assert uploaded.status_code == 200

    selected = client.post(
        "/api/runs/delete",
        json={"mode": "selected", "run_ids": [first, first]},
    )
    assert selected.status_code == 200
    assert selected.json()["deleted_run_ids"] == [first]
    assert selected.json()["deleted_count"] == 1
    assert selected.json()["reclaimed_bytes"] >= len(b"history payload")
    assert client.get(f"/api/runs/{first}").status_code == 404
    container = cast(Any, client.app).state.container
    assert not container.workspace.run_dir(first).exists()

    invalid_confirmation = client.post(
        "/api/runs/delete",
        json={"mode": "all", "confirmation": "全部"},
    )
    assert invalid_confirmation.status_code == 422

    cleared = client.post(
        "/api/runs/delete",
        json={"mode": "all", "confirmation": "清空全部"},
    )
    assert cleared.status_code == 200
    assert cleared.json()["deleted_run_ids"] == [second]
    assert client.get("/api/runs").json() == []

    database_path = container.repository.database_path
    with sqlite3.connect(database_path) as db:
        for table in (
            "runs",
            "steps",
            "events",
            "permissions",
            "user_requests",
            "uploaded_files",
            "artifacts",
            "run_grants",
            "run_skills",
        ):
            assert (
                db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0  # noqa: S608
            )


def test_history_deletion_is_all_or_nothing_and_blocks_active_runs(
    client: TestClient,
) -> None:
    idle = create_run(client)["run"]["run_id"]
    active = create_run(client)["run"]["run_id"]
    repository = cast(Any, client.app).state.container.repository
    asyncio.run(
        repository.set_run_status(
            active,
            RunStatus.QUEUED,
            expected={RunStatus.CREATED},
        )
    )

    blocked = client.post(
        "/api/runs/delete",
        json={"mode": "selected", "run_ids": [idle, active]},
    )
    assert blocked.status_code == 409
    assert active in blocked.text
    assert client.get(f"/api/runs/{idle}").status_code == 200

    missing = client.post(
        "/api/runs/delete",
        json={"mode": "selected", "run_ids": [idle, "run_missing"]},
    )
    assert missing.status_code == 404
    assert client.get(f"/api/runs/{idle}").status_code == 200


@pytest.mark.asyncio
async def test_history_deletion_restores_staged_workspace_when_database_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Repository(tmp_path / "eeg_agent.db")
    workspace = WorkspaceManager(tmp_path / "runs")
    deletion = RunDeletionService(repository, workspace)
    await repository.initialize()
    run = await repository.create_run(
        goal=RunGoal(goal="rollback"),
        max_turns=2,
        auto_allow_tools=set(),
    )
    marker = workspace.ensure_run(run.run_id) / "uploads" / "marker.txt"
    marker.write_text("keep", encoding="utf-8")

    async def fail_delete(run_ids: list[str]) -> None:
        del run_ids
        raise RuntimeError("database failure")

    monkeypatch.setattr(repository, "delete_runs", fail_delete)
    with pytest.raises(RuntimeError, match="database failure"):
        await deletion.delete([run.run_id], active_task_ids=set())

    assert marker.read_text(encoding="utf-8") == "keep"
    assert not any((workspace.runs_dir / ".trash").iterdir())


@pytest.mark.asyncio
async def test_history_recovery_restores_or_finishes_staged_deletions(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "eeg_agent.db")
    workspace = WorkspaceManager(tmp_path / "runs")
    deletion = RunDeletionService(repository, workspace)
    await repository.initialize()
    run = await repository.create_run(
        goal=RunGoal(goal="recover"),
        max_turns=2,
        auto_allow_tools=set(),
    )
    run_dir = workspace.ensure_run(run.run_id)
    marker = run_dir / "uploads" / "marker.txt"
    marker.write_text("restore", encoding="utf-8")
    trash = workspace.runs_dir / ".trash"
    trash.mkdir()
    staged = trash / f"{run.run_id}.crash.trash"
    run_dir.replace(staged)

    orphan = trash / "run_deleted.crash.trash"
    orphan.mkdir()
    (orphan / "old.txt").write_text("remove", encoding="utf-8")
    await deletion.recover_staged_deletions()

    assert marker.read_text(encoding="utf-8") == "restore"
    assert not orphan.exists()
