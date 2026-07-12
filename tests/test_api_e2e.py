from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import create_run, wait_for_status
from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from eeg_agent.domain import PlanAction, PlannerDecision, RunStatus
from eeg_agent.models import MockModelClient


def test_health_and_tool_discovery(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "database_schema": 2,
        "model_provider": "mock",
        "model_configured": True,
    }
    tools = client.get("/api/tools")
    assert tools.status_code == 200
    assert {item["name"] for item in tools.json()} == {
        "list_workspace",
        "read_file",
        "write_artifact",
        "write_markdown_report",
        "parse_result_table",
        "inspect_eeg_dataset",
    }
    assert client.get("/api/tools/write_artifact").json()["permission_level"] == "configurable"
    assert client.get("/api/tools/missing").status_code == 404
    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    assert {item["name"]: item["status"] for item in capabilities.json()} == {
        "web_harness": "available",
        "result_table_analysis": "available",
        "matlab_eeglab_inspection": "unconfigured",
        "rag": "unavailable",
        "vision_analysis": "unavailable",
        "model_fine_tuning": "unavailable",
        "pdf_export": "unavailable",
    }
    assert client.get("/api/system/model").json()["provider"] == "mock"
    assert client.get("/api/system/matlab").json()["configured"] is False


def test_web_can_configure_and_reset_runtime_model_without_echoing_secret(
    client: TestClient,
) -> None:
    configured = client.put(
        "/api/system/model",
        json={
            "provider": "openai_compatible",
            "base_url": "https://models.example.test/v1",
            "model": "demo-model",
            "api_key": "super-secret-key",
        },
    )

    assert configured.status_code == 200
    assert configured.json() == {
        "provider": "openai_compatible",
        "model": "demo-model",
        "base_url": "https://models.example.test/v1",
        "configured": True,
        "has_api_key": True,
        "persistence": "memory_only",
    }
    assert "super-secret-key" not in configured.text
    assert client.get("/api/system/model").json() == configured.json()

    invalid = client.put(
        "/api/system/model",
        json={
            "provider": "openai_compatible",
            "base_url": "file:///tmp/model",
            "model": "bad",
            "api_key": "secret",
        },
    )
    assert invalid.status_code == 422

    reset = client.post("/api/system/model/reset")
    assert reset.status_code == 200
    assert reset.json() == {
        "provider": "mock",
        "model": "mock",
        "base_url": None,
        "configured": True,
        "has_api_key": False,
        "persistence": "memory_only",
    }


def test_model_explicitly_activates_project_skill(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / ".data")
    model = MockModelClient(
        [
            PlannerDecision(
                reasoning_summary="Activate the relevant project guidance.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="input-triage",
            ),
        ]
    )

    with TestClient(create_app(settings, model)) as test_client:
        skill_names = {item["name"] for item in test_client.get("/api/skills").json()}
        assert "input-triage" in skill_names
        detail = create_run(test_client)
        run_id = detail["run"]["run_id"]
        test_client.post(f"/api/runs/{run_id}/continue", json={"max_steps": 1})
        interrupted = wait_for_status(test_client, run_id, RunStatus.INTERRUPTED)
        assert interrupted["active_skills"] == ["input-triage"]


def test_complete_mock_lifecycle_with_sse_replay(client: TestClient) -> None:
    detail = create_run(client, audience="课程实验报告")
    run_id = detail["run"]["run_id"]
    upload = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("notes.txt", "ERP condition summary", "text/plain")},
    )
    assert upload.status_code == 200
    assert upload.json()["files"][0]["sha256"]

    started = client.post(f"/api/runs/{run_id}/continue", json={})
    assert started.status_code == 202
    waiting_permission = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    permission = waiting_permission["pending_permission"]
    assert isinstance(permission, dict)
    assert permission["tool_name"] == "write_artifact"

    approved = client.post(
        f"/api/permissions/{permission['request_id']}",
        json={"decision": "approve", "scope": "run"},
    )
    assert approved.status_code == 202
    waiting_input = wait_for_status(client, run_id, RunStatus.NEED_USER_INPUT)
    input_request = waiting_input["pending_user_input"]
    assert isinstance(input_request, dict)

    answered = client.post(
        f"/api/runs/{run_id}/input",
        json={"request_id": input_request["request_id"], "answer": "强调 N2 条件差异"},
    )
    assert answered.status_code == 202
    report_permission_state = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    report_permission = report_permission_state["pending_permission"]
    assert report_permission["tool_name"] == "write_markdown_report"
    approved_report = client.post(
        f"/api/permissions/{report_permission['request_id']}",
        json={"decision": "approve", "scope": "run"},
    )
    assert approved_report.status_code == 202
    complete = wait_for_status(client, run_id, RunStatus.COMPLETED)
    assert complete["run"]["final_response"]
    assert {item["relative_path"] for item in complete["artifacts"]} == {
        "artifacts/analysis_notes.md",
        "artifacts/summary.md",
    }

    artifacts = client.get(f"/api/runs/{run_id}/artifacts").json()
    summary = next(item for item in artifacts if item["relative_path"].endswith("summary.md"))
    download = client.get(f"/api/runs/{run_id}/artifacts/{summary['artifact_id']}")
    assert download.status_code == 200
    assert "N2" in download.text

    events = client.get(f"/api/runs/{run_id}/events", params={"follow": "false"})
    assert events.status_code == 200
    assert "event: permission.requested" in events.text
    assert "event: run.status_changed" in events.text
    ids = [int(value) for value in re.findall(r"^id: (\d+)$", events.text, re.MULTILINE)]
    replay = client.get(
        f"/api/runs/{run_id}/events",
        params={"follow": "false"},
        headers={"Last-Event-ID": str(ids[-2])},
    )
    replay_ids = [int(value) for value in re.findall(r"^id: (\d+)$", replay.text, re.MULTILINE)]
    assert replay_ids == [ids[-1]]


def test_mock_completes_result_table_path(client: TestClient) -> None:
    detail = create_run(client)
    run_id = detail["run"]["run_id"]
    uploaded = client.post(
        f"/api/runs/{run_id}/uploads",
        files={
            "files": (
                "n2.csv",
                "比较,成分,p值,是否显著\n不一致 vs 一致,N2,0.01,显著\n",
                "text/csv",
            )
        },
    )
    assert uploaded.status_code == 200
    client.post(f"/api/runs/{run_id}/continue", json={})
    write_state = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    assert write_state["pending_permission"]["tool_name"] == "write_artifact"
    client.post(
        f"/api/permissions/{write_state['pending_permission']['request_id']}",
        json={"decision": "approve", "scope": "run"},
    )
    question = wait_for_status(client, run_id, RunStatus.NEED_USER_INPUT)
    client.post(
        f"/api/runs/{run_id}/input",
        json={"request_id": question["pending_user_input"]["request_id"], "answer": "N2"},
    )
    report_state = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    assert report_state["pending_permission"]["tool_name"] == "write_markdown_report"
    client.post(
        f"/api/permissions/{report_state['pending_permission']['request_id']}",
        json={"decision": "approve", "scope": "run"},
    )
    completed = wait_for_status(client, run_id, RunStatus.COMPLETED)
    assert {artifact["relative_path"] for artifact in completed["artifacts"]} >= {
        "artifacts/parsed_results.json",
        "artifacts/summary.md",
    }


def test_mock_completes_audited_eeg_path(tmp_path: Path) -> None:
    summary = json.dumps(
        {
            "dataset_name": "sample",
            "file_format": "set",
            "sampling_rate": 200,
            "channel_count": 2,
            "channel_names": ["Fz", "Cz"],
            "point_count": 400,
            "trial_count": 1,
            "time_min_seconds": 0,
            "time_max_seconds": 1.995,
            "duration_seconds": 2,
            "event_count": 2,
            "event_types": ["1", "2"],
            "declared_bad_channels": [],
            "reference": "common",
            "eeglab_version": "test",
            "matlab_version": "test",
            "warnings": [],
        }
    )
    fake_matlab = tmp_path / "matlab"
    fake_matlab.write_text(
        f"#!/bin/sh\nprintf '%s' '{summary}' > \"$EEG_AGENT_EEG_OUTPUT\"\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    settings = Settings(
        data_dir=tmp_path / ".data",
        matlab_executable=fake_matlab,
        eeglab_root=tmp_path / "eeglab",
    )
    with TestClient(create_app(settings)) as test_client:
        detail = create_run(test_client)
        run_id = detail["run"]["run_id"]
        test_client.post(
            f"/api/runs/{run_id}/uploads",
            files={"files": ("sample.set", b"fixture", "application/octet-stream")},
        )
        test_client.post(f"/api/runs/{run_id}/continue", json={})
        inspect_state = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert inspect_state["pending_permission"]["tool_name"] == "inspect_eeg_dataset"
        test_client.post(
            f"/api/permissions/{inspect_state['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        write_state = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert write_state["pending_permission"]["tool_name"] == "write_artifact"
        test_client.post(
            f"/api/permissions/{write_state['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        question = wait_for_status(test_client, run_id, RunStatus.NEED_USER_INPUT)
        test_client.post(
            f"/api/runs/{run_id}/input",
            json={"request_id": question["pending_user_input"]["request_id"], "answer": "metadata"},
        )
        report_state = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        test_client.post(
            f"/api/permissions/{report_state['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        completed = wait_for_status(test_client, run_id, RunStatus.COMPLETED)
        assert {artifact["relative_path"] for artifact in completed["artifacts"]} >= {
            "artifacts/eeg_dataset_summary.json",
            "artifacts/summary.md",
        }


def test_once_permission_requires_second_approval(client: TestClient) -> None:
    detail = create_run(client)
    run_id = detail["run"]["run_id"]
    client.post(f"/api/runs/{run_id}/continue", json={})
    first = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    permission = first["pending_permission"]
    client.post(
        f"/api/permissions/{permission['request_id']}",
        json={"decision": "approve", "scope": "once"},
    )
    question = wait_for_status(client, run_id, RunStatus.NEED_USER_INPUT)
    user_request = question["pending_user_input"]
    client.post(
        f"/api/runs/{run_id}/input",
        json={"request_id": user_request["request_id"], "answer": "focus"},
    )
    second = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    assert second["pending_permission"]["request_id"] != permission["request_id"]


def test_permission_rejection_and_validation(client: TestClient) -> None:
    detail = create_run(client)
    run_id = detail["run"]["run_id"]
    client.post(f"/api/runs/{run_id}/continue", json={})
    waiting = wait_for_status(client, run_id, RunStatus.NEED_PERMISSION)
    permission = waiting["pending_permission"]
    rejected = client.post(
        f"/api/permissions/{permission['request_id']}",
        json={"decision": "reject", "feedback": "不要写初始说明"},
    )
    assert rejected.status_code == 202
    wait_for_status(client, run_id, RunStatus.NEED_USER_INPUT)
    duplicate = client.post(
        f"/api/permissions/{permission['request_id']}",
        json={"decision": "reject"},
    )
    assert duplicate.status_code == 409
    invalid_scope = client.post(
        f"/api/permissions/{permission['request_id']}",
        json={"decision": "reject", "scope": "run"},
    )
    assert invalid_scope.status_code == 422


def test_upload_and_run_validation(client: TestClient) -> None:
    assert create_run(client)
    assert (
        client.post(
            "/api/runs",
            json={"goal": "x", "auto_allow_tools": ["missing"]},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/runs",
            json={"goal": "x", "auto_allow_tools": ["list_workspace"]},
        ).status_code
        == 422
    )
    detail = create_run(client)
    run_id = detail["run"]["run_id"]
    bad_extension = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("danger.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_extension.status_code == 400
    first = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("same.txt", b"one", "text/plain")},
    )
    assert first.status_code == 200
    duplicate = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("same.txt", b"two", "text/plain")},
    )
    assert duplicate.status_code == 409
    assert client.get("/api/runs/run_missing").status_code == 404
    assert client.get(f"/api/runs/{run_id}/artifacts/missing").status_code == 404
    invalid_event = client.get(
        f"/api/runs/{run_id}/events",
        params={"follow": "false"},
        headers={"Last-Event-ID": "nope"},
    )
    assert invalid_event.status_code == 400


def test_step_limit_max_turns_and_cancel(client: TestClient) -> None:
    limited = create_run(client)
    limited_id = limited["run"]["run_id"]
    client.post(f"/api/runs/{limited_id}/continue", json={"max_steps": 1})
    state = wait_for_status(client, limited_id, RunStatus.INTERRUPTED)
    assert state["run"]["turn_count"] == 1

    maxed = create_run(client, max_turns=1)
    maxed_id = maxed["run"]["run_id"]
    client.post(f"/api/runs/{maxed_id}/continue", json={})
    wait_for_status(client, maxed_id, RunStatus.MAX_TURNS_REACHED)

    cancellable = create_run(client)
    cancellable_id = cancellable["run"]["run_id"]
    cancelled = client.post(f"/api/runs/{cancellable_id}/cancel")
    assert cancelled.status_code == 202
    assert wait_for_status(client, cancellable_id, RunStatus.CANCELLED)
    assert client.post(f"/api/runs/{cancellable_id}/cancel").status_code == 409
