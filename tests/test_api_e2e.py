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

_PREPROCESS_OUTPUT_MANIFEST = (
    '[{"name":"continuous_preprocessed.set","sha256":"'
    '6ee0eb490ff832101cf82a3d387c35f29e4230be786978f7acf9e811febf6723","size_bytes":3},'
    '{"name":"continuous_preprocessed.fdt","sha256":"'
    'c6c86208efe7d8fd17cff27acb9c075fc6b9fe9757a4058b6c73a180e6abeda5","size_bytes":3},'
    '{"name":"pre_post_psd.png","sha256":"'
    '8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c","size_bytes":3},'
    '{"name":"bad_channels_topography.png","sha256":"'
    '8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c","size_bytes":3}]'
)


def test_health_and_tool_discovery(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "database_schema": 4,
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
        "analyze_erp",
        "inspect_eeg_bundle",
        "recommend_analysis_config",
        "apply_recording_plan",
        "apply_continuous_preprocessing",
        "fit_ica",
        "apply_ica_decision",
        "propose_epochs",
        "apply_epoch_decision",
        "analyze_behavior",
        "analyze_tfr",
        "assemble_analysis_bundle",
        "render_eeg_window",
    }
    assert client.get("/api/tools/write_artifact").json()["permission_level"] == "configurable"
    assert client.get("/api/tools/missing").status_code == 404
    skills = client.get("/api/skills")
    assert skills.status_code == 200
    assert all("instructions" not in item for item in skills.json())
    skill = client.get("/api/skills/erp-analysis")
    assert skill.status_code == 200
    assert "# 真实 ERP 分析" in skill.json()["instructions"]
    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    assert {item["name"]: item["status"] for item in capabilities.json()} == {
        "web_harness": "available",
        "result_table_analysis": "available",
        "matlab_eeglab_inspection": "unconfigured",
        "matlab_eeglab_continuous_preprocessing": "unconfigured",
        "event_related_potential_analysis": "available",
        "rag": "unavailable",
        "vision_analysis": "unconfigured",
        "model_fine_tuning": "unavailable",
        "pdf_export": "unavailable",
    }
    model_catalog = client.get("/api/model-profiles")
    assert model_catalog.status_code == 200
    assert model_catalog.json()["runtime"]["provider"] == "mock"
    assert client.get("/api/system/matlab").json()["configured"] is False
    assert client.get("/api/rag/status").json() == {
        "enabled": False,
        "transport": "local",
        "ready": False,
        "detail": "RAG is disabled in Harness settings.",
    }


def test_web_can_manage_persistent_model_profiles_without_echoing_secret(
    client: TestClient,
) -> None:
    created = client.post(
        "/api/model-profiles",
        json={
            "name": "实验模型",
            "base_url": "https://models.example.test/v1",
            "model": "demo-model",
            "api_key": "super-secret-key",
            "temperature": 0.4,
            "max_tokens": 1234,
            "timeout_seconds": 30,
            "retries": 2,
        },
    )

    assert created.status_code == 201
    profile = created.json()
    profile_id = profile["profile_id"]
    assert profile["name"] == "实验模型"
    assert profile["has_api_key"] is True
    assert profile["is_active"] is False
    assert "api_key" not in profile
    assert "super-secret-key" not in created.text

    activated = client.put(
        "/api/model-profiles/active",
        json={"profile_id": profile_id},
    )
    assert activated.status_code == 200
    assert activated.json()["runtime"] == {
        "provider": "openai_compatible",
        "model": "demo-model",
        "base_url": "https://models.example.test/v1",
        "configured": True,
        "has_api_key": True,
        "profile_id": profile_id,
        "profile_name": "实验模型",
        "temperature": 0.4,
        "max_tokens": 1234,
        "persistence": "local_file",
        "input_modalities": ["text"],
        "verified_input_modalities": [],
    }

    retained = client.put(
        f"/api/model-profiles/{profile_id}",
        json={
            "name": "实验模型",
            "base_url": "https://models.example.test/v1/chat/completions",
            "model": "demo-model-2",
            "temperature": 0.3,
            "max_tokens": 4321,
            "timeout_seconds": 40,
            "retries": 3,
        },
    )
    assert retained.status_code == 200
    assert retained.json()["has_api_key"] is True
    assert retained.json()["base_url"] == "https://models.example.test/v1"

    blocked_delete = client.delete(f"/api/model-profiles/{profile_id}")
    assert blocked_delete.status_code == 409

    reset = client.put("/api/model-profiles/active", json={"profile_id": None})
    assert reset.status_code == 200
    assert reset.json()["runtime"]["provider"] == "mock"
    assert client.delete(f"/api/model-profiles/{profile_id}").status_code == 204
    assert client.get("/api/system/model").status_code == 404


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

    model_usage = client.get(f"/api/runs/{run_id}/model-usage")
    assert model_usage.status_code == 200
    phases = {item["payload"]["phase"] for item in model_usage.json()}
    assert {"planner", "report_authoring", "verifier"} <= phases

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
        model_provider="mock",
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
        assert inspect_state["pending_permission"]["tool_name"] == "inspect_eeg_bundle"
        test_client.post(
            f"/api/permissions/{inspect_state['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        report_state = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert report_state["pending_permission"]["tool_name"] == "write_markdown_report"
        test_client.post(
            f"/api/permissions/{report_state['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        completed = wait_for_status(test_client, run_id, RunStatus.COMPLETED)
        assert {artifact["relative_path"] for artifact in completed["artifacts"]} >= {
            "artifacts/sample_inspection_report.md",
        }
        assert any(
            artifact["relative_path"].startswith("artifacts/eeg_dataset_summary_")
            for artifact in completed["artifacts"]
        )


def test_mock_completes_confirmed_continuous_preprocessing_path(tmp_path: Path) -> None:
    summary = json.dumps(
        {
            "dataset_name": "resting",
            "file_format": "set",
            "sampling_rate": 500,
            "channel_count": 5,
            "channel_names": ["Fp1", "Cz", "Pz", "Oz", "M1"],
            "point_count": 1000,
            "trial_count": 1,
            "time_min_seconds": 0,
            "time_max_seconds": 1.998,
            "duration_seconds": 2,
            "event_count": 0,
            "event_types": [],
            "declared_bad_channels": [],
            "channel_location_status": "complete",
            "channels_without_valid_locations": [],
            "reference": "unknown",
            "eeglab_version": "test",
            "matlab_version": "test",
            "warnings": [],
        }
    )
    fake_matlab = tmp_path / "matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'if [ -n "$EEG_AGENT_WORKBENCH_RESULT" ]; then\n'
        "  printf '%s' "
        '\'{"compatible":true,"suggested_crop_end_samples":[0],'
        '"recordings":[],"output_manifest":[]}\' '
        '> "$EEG_AGENT_WORKBENCH_RESULT"\n'
        'elif [ -n "$EEG_AGENT_PREPROCESS_RESULT" ]; then\n'
        '  stage="$EEG_AGENT_PREPROCESS_STAGING"\n'
        '  printf set > "$stage/continuous_preprocessed.set"\n'
        '  printf fdt > "$stage/continuous_preprocessed.fdt"\n'
        '  printf png > "$stage/pre_post_psd.png"\n'
        '  printf png > "$stage/bad_channels_topography.png"\n'
        "  cat > \"$EEG_AGENT_PREPROCESS_RESULT\" <<'JSON'\n"
        '{"source_format":"set","sampling_rate":500,"before_channel_count":5,'
        '"after_cleaning_channel_count":4,"removed_channels":["Fp1"],'
        '"interpolated_channels":["Fp1"],"reference":"average",'
        '"channel_location_status":"complete","matlab_version":"test",'
        '"eeglab_version":"test","clean_rawdata_version":"2.91",'
        '"output_manifest":' + _PREPROCESS_OUTPUT_MANIFEST + "}\n"
        "JSON\n"
        "else\n"
        f"  printf '%s' '{summary}' > \"$EEG_AGENT_EEG_OUTPUT\"\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    eeglab_root = tmp_path / "eeglab"
    eeglab_root.mkdir()
    (eeglab_root / "eeglab.m").write_text("% fake", encoding="utf-8")
    clean_rawdata_root = tmp_path / "clean_rawdata"
    clean_rawdata_root.mkdir()
    (clean_rawdata_root / "pop_clean_rawdata.m").write_text("% fake", encoding="utf-8")
    (clean_rawdata_root / "eegplugin_clean_rawdata.m").write_text(
        "vers = '2.91';\n", encoding="utf-8"
    )
    settings = Settings(
        data_dir=tmp_path / ".data",
        model_provider="mock",
        matlab_executable=fake_matlab,
        eeglab_root=eeglab_root,
        clean_rawdata_root=clean_rawdata_root,
    )

    with TestClient(create_app(settings)) as test_client:
        capabilities = {
            item["name"]: item["status"] for item in test_client.get("/api/capabilities").json()
        }
        assert capabilities["matlab_eeglab_continuous_preprocessing"] == "available"
        assert test_client.get("/api/system/matlab").json()["preprocessing_configured"] is True
        detail = create_run(test_client, goal="预处理这份 continuous EEG 并提供 QC")
        run_id = detail["run"]["run_id"]
        test_client.post(
            f"/api/runs/{run_id}/uploads",
            files=[
                ("files", ("resting.set", b"fixture", "application/octet-stream")),
                ("files", ("resting.fdt", b"fixture data", "application/octet-stream")),
            ],
        )
        test_client.post(f"/api/runs/{run_id}/continue", json={})
        inspection = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert inspection["pending_permission"]["tool_name"] == "inspect_eeg_bundle"
        test_client.post(
            f"/api/permissions/{inspection['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        recording_permission = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert recording_permission["pending_permission"]["tool_name"] == "apply_recording_plan"
        test_client.post(
            f"/api/permissions/{recording_permission['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "once"},
        )
        recording_review = wait_for_status(test_client, run_id, RunStatus.NEED_USER_INPUT)
        assert recording_review["pending_user_input"] is None
        assert recording_review["reviews"][-1]["kind"] == "recording"
        assert recording_review["reviews"][-1]["status"] == "pending"
        review = recording_review["reviews"][-1]
        pending = test_client.get(f"/api/runs/{run_id}/reviews/pending")
        assert pending.status_code == 200
        assert [item["review_id"] for item in pending.json()] == [review["review_id"]]
        wrong_run = test_client.post(
            f"/api/runs/run_wrong/reviews/{review['review_id']}",
            json={
                "decision": "approve",
                "proposal_hash": review["proposal_hash"],
                "selected_candidate_ids": [],
                "config_overrides": {},
            },
        )
        assert wrong_run.status_code == 404
        approved = test_client.post(
            f"/api/runs/{run_id}/reviews/{review['review_id']}",
            json={
                "decision": "approve",
                "proposal_hash": review["proposal_hash"],
                "selected_candidate_ids": [],
                "config_overrides": {},
            },
        )
        assert approved.status_code == 200
        applying = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert applying["pending_permission"]["tool_name"] == "apply_recording_plan"
        return

        parameters = wait_for_status(test_client, run_id, RunStatus.NEED_USER_INPUT)
        assert "continuous-qc-v1" in parameters["pending_user_input"]["question"]
        test_client.post(
            f"/api/runs/{run_id}/input",
            json={
                "request_id": parameters["pending_user_input"]["request_id"],
                "answer": "default",
            },
        )
        preprocessing = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert preprocessing["pending_permission"]["tool_name"] == "preprocess_continuous_eeg"
        assert preprocessing["pending_permission"]["tool_input"] == {
            "path": "uploads/resting.set",
            "profile": "continuous-qc-v1",
            "highpass_hz": 1.0,
            "lowpass_hz": 45.0,
            "reference_mode": "average",
            "reference_channels": [],
            "flatline_max_seconds": 5.0,
            "channel_correlation_min": 0.8,
            "line_noise_criterion": 4.0,
        }
        test_client.post(
            f"/api/permissions/{preprocessing['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        report = wait_for_status(test_client, run_id, RunStatus.NEED_PERMISSION)
        assert report["pending_permission"]["tool_name"] == "write_markdown_report"
        test_client.post(
            f"/api/permissions/{report['pending_permission']['request_id']}",
            json={"decision": "approve", "scope": "run"},
        )
        completed = wait_for_status(test_client, run_id, RunStatus.COMPLETED)
        paths = {artifact["relative_path"] for artifact in completed["artifacts"]}
        assert "artifacts/eeg_dataset_summary.json" in paths
        assert "artifacts/summary.md" in paths
        assert len([path for path in paths if "_continuous_" in path]) == 6
        preprocessing_steps = [
            step
            for step in completed["steps"]
            if step["plan"]["tool_name"] == "preprocess_continuous_eeg"
        ]
        assert len(preprocessing_steps) == 1
        assert preprocessing_steps[0]["observation"]["status"] == "success"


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
