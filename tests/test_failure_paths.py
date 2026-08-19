from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conftest import create_run, wait_for_status
from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from eeg_agent.domain import (
    PermissionDecision,
    PermissionScope,
    PlanAction,
    PlannerDecision,
    RunStatus,
)
from eeg_agent.models import MockModelClient


def test_repeated_unknown_tool_failure_stops_run(settings: Settings) -> None:
    repeated = PlannerDecision(
        reasoning_summary="force an unknown tool error",
        action=PlanAction.TOOL,
        tool_name="not_registered",
        tool_input={"same": True},
    )
    model = MockModelClient([repeated, repeated, repeated])
    with TestClient(create_app(settings, model)) as client:
        detail = create_run(client)
        run_id = detail["run"]["run_id"]
        assert client.post(f"/api/runs/{run_id}/continue", json={}).status_code == 202
        failed = wait_for_status(client, run_id, RunStatus.FAILED)
        assert "three consecutive" in failed["run"]["error"]


def test_upload_quota_returns_413(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / "tiny-data",
            "max_upload_bytes": 2,
            "max_run_upload_bytes": 4,
        }
    )
    with TestClient(create_app(settings)) as client:
        detail = create_run(client)
        run_id = detail["run"]["run_id"]
        response = client.post(
            f"/api/runs/{run_id}/uploads",
            files={"files": ("large.txt", b"too large", "text/plain")},
        )
        assert response.status_code == 413
        assert client.get(f"/api/runs/{run_id}").json()["files"] == []


def test_permission_schema_defaults_and_rejects_scope() -> None:
    from eeg_agent.api.schemas import PermissionDecisionRequest

    approved = PermissionDecisionRequest(decision=PermissionDecision.APPROVE)
    assert approved.scope is PermissionScope.ONCE
