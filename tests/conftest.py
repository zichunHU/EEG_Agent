from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from eeg_agent.domain import RunStatus


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "max_upload_bytes": 1_000_000,
            "max_run_upload_bytes": 2_000_000,
            "sse_heartbeat_seconds": 0.05,
            "sse_poll_seconds": 0.01,
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            # Keep the generic API fixture isolated from a developer .env.
            # RAG-specific tests opt in explicitly when they need the integration.
            "rag_enabled": False,
            "rag_transport": "local",
        }
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def create_run(client: TestClient, **overrides: object) -> dict[str, Any]:
    body: dict[str, object] = {
        "goal": "验证 EEG Agent harness 自主闭环",
        "constraints": {"paradigm_id": "sub03-ui"},
        # Permission lifecycle tests opt into the legacy/manual UX explicitly.
        # The public API default is autonomous for normal EEG Runs.
        "permission_mode": "manual",
    }
    body.update(overrides)
    response = client.post("/api/runs", json=body)
    assert response.status_code == 201, response.text
    return cast(dict[str, Any], response.json())


def wait_for_status(
    client: TestClient,
    run_id: str,
    expected: RunStatus | set[RunStatus],
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    expected_set = {expected} if isinstance(expected, RunStatus) else expected
    deadline = time.monotonic() + timeout
    latest: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200, response.text
        latest = response.json()
        run = latest["run"]
        if run["status"] in expected_set:
            return latest
        time.sleep(0.01)
    raise AssertionError(f"Run did not reach {expected_set}; latest={latest}")
