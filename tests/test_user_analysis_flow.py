from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import create_run, wait_for_status
from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from eeg_agent.domain import RunStatus
from eeg_agent.tools.matlab import EegDatasetSummary


def _summary(name: str, file_format: str) -> EegDatasetSummary:
    return EegDatasetSummary(
        dataset_name=name,
        file_format=file_format,
        sampling_rate=500,
        channel_count=2,
        channel_names=["Fz", "Cz"],
        point_count=1_000,
        trial_count=1,
        time_min_seconds=0,
        time_max_seconds=1.998,
        duration_seconds=2,
        event_count=3,
        event_types=["S 1", "S 2"],
        declared_bad_channels=[],
        reference="average",
        eeglab_version="test",
        matlab_version="test",
        warnings=[],
    )


def _app_with_fake_inspection(tmp_path: Path) -> FastAPI:
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
        }
    )
    app = create_app(settings)
    tool = app.state.container.registry.get("inspect_eeg_bundle")
    assert tool is not None

    async def inspect(source: Path, destination: Path) -> EegDatasetSummary:
        summary = _summary(source.stem, source.suffix.lstrip("."))
        await asyncio.to_thread(
            destination.write_text,
            summary.model_dump_json(),
            encoding="utf-8",
        )
        return summary

    tool.runner.inspect = inspect
    return app


@pytest.mark.parametrize(
    ("files", "name"),
    [
        ([("sample.set", b"fixture", "application/octet-stream")], "sample"),
        (
            [
                (
                    "sub03.vhdr",
                    b"Brain Vision Data Exchange Header File Version 1.0\n"
                    b"[Common Infos]\nDataFile=sub03.eeg\nMarkerFile=sub03.vmrk\n",
                    "text/plain",
                ),
                ("sub03.eeg", b"raw", "application/octet-stream"),
                ("sub03.vmrk", b"markers", "text/plain"),
            ],
            "sub03",
        ),
    ],
)
def test_user_analysis_auto_approves_set_and_brainvision(
    tmp_path: Path,
    files: list[tuple[str, bytes, str]],
    name: str,
) -> None:
    app = _app_with_fake_inspection(tmp_path)
    with TestClient(app) as client:
        created = create_run(client, permission_mode="auto")
        run_id = created["run"]["run_id"]
        assert created["run"]["goal"]["constraints"]["permission_mode"] == "auto"
        uploaded = client.post(
            f"/api/runs/{run_id}/uploads",
            files=[("files", file) for file in files],
        )
        assert uploaded.status_code == 200, uploaded.text

        started = client.post(f"/api/runs/{run_id}/continue", json={})
        assert started.status_code == 202
        completed = wait_for_status(client, run_id, RunStatus.COMPLETED)

        assert completed["pending_permission"] is None
        paths = {artifact["relative_path"] for artifact in completed["artifacts"]}
        assert any(path.startswith("artifacts/eeg_dataset_summary_") for path in paths)
        assert f"artifacts/{name}_inspection_report.md" in paths
        events = client.get(f"/api/runs/{run_id}/events", params={"follow": "false"})
        assert events.status_code == 200
        assert "event: permission.auto_granted" in events.text
        assert "permission granted automatically" in events.text


def test_user_facing_run_defaults_to_autonomous_tool_execution(tmp_path: Path) -> None:
    app = _app_with_fake_inspection(tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            json={
                "goal": "只读检查上传的 EEG 数据并生成报告",
                "constraints": {"paradigm_id": "sub03-ui"},
            },
        )
        assert response.status_code == 201, response.text
        detail = response.json()
        assert detail["run"]["goal"]["constraints"]["permission_mode"] == "auto"


def test_user_analysis_failure_is_terminal_without_permission_wait(tmp_path: Path) -> None:
    app = _app_with_fake_inspection(tmp_path)
    tool = app.state.container.registry.get("inspect_eeg_bundle")
    assert tool is not None

    async def fail_inspection(source: Path, destination: Path) -> EegDatasetSummary:
        del source, destination
        raise RuntimeError("MATLAB/EEGLAB test failure")

    tool.runner.inspect = fail_inspection
    with TestClient(app) as client:
        created = create_run(client, permission_mode="auto")
        run_id = created["run"]["run_id"]
        uploaded = client.post(
            f"/api/runs/{run_id}/uploads",
            files={"files": ("broken.set", b"fixture", "application/octet-stream")},
        )
        assert uploaded.status_code == 200
        assert client.post(f"/api/runs/{run_id}/continue", json={}).status_code == 202

        failed = wait_for_status(client, run_id, RunStatus.FAILED)
        assert failed["pending_permission"] is None
        assert "three consecutive" in failed["run"]["error"]
        failed_steps = [
            step for step in failed["steps"] if step["plan"]["tool_name"] == "inspect_eeg_bundle"
        ]
        assert len(failed_steps) == 3
        assert all(
            step["observation"]["error_code"] == "tool_execution_error" for step in failed_steps
        )
        events = client.get(f"/api/runs/{run_id}/events", params={"follow": "false"})
        assert "event: permission.auto_granted" in events.text
