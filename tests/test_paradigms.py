from __future__ import annotations

import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import mne  # type: ignore[import-untyped]
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import savemat  # type: ignore[import-untyped]

import eeg_agent.tools.analysis as analysis
from eeg_agent.domain import RunConstraints, RunGoal
from eeg_agent.paradigms import (
    ParadigmConfig,
    ParadigmRegistry,
    apply_event_mapping,
    default_paradigm_registry,
    normalize_event_code,
)
from eeg_agent.storage import Repository
from eeg_agent.tools.analysis import (
    AnalyzeBehaviorTool,
    AnalyzeErpWorkbenchTool,
    BehaviorInput,
    ErpWorkbenchInput,
    TfrInput,
)
from eeg_agent.tools.base import ToolContext
from eeg_agent.tools.workbench import (
    RecommendAnalysisConfigInput,
    RecommendAnalysisConfigTool,
)
from eeg_agent.workspace import WorkspaceManager


def test_paradigm_registry_supports_alternate_event_numbers(tmp_path: Path) -> None:
    source = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    source.update(
        {
            "paradigm_id": "alternate-p300",
            "name": "Alternate P300",
            "events": {
                "101": "standard",
                "102": "target",
                "210": "correct_response",
                "211": "incorrect_response",
                "boundary": "boundary",
            },
        }
    )
    source["conditions"]["standard"]["event_codes"] = ["101"]
    source["conditions"]["target"]["event_codes"] = ["102"]
    source["responses"] = {
        "correct": ["210"],
        "incorrect": ["211"],
        "boundary": ["boundary"],
    }
    directory = tmp_path / "paradigms"
    directory.mkdir()
    (directory / "alternate.json").write_text(
        json.dumps(source, ensure_ascii=False),
        encoding="utf-8",
    )

    paradigm = ParadigmRegistry(directory).get("alternate-p300")

    assert paradigm.event_to_condition == {"101": "standard", "102": "target"}
    assert paradigm.responses.correct == ["210"]
    assert paradigm.erp.components["P300"].time_window_seconds == (0.3, 0.6)


def test_paradigm_validation_rejects_ambiguous_or_unsafe_configurations() -> None:
    base = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    invalid_payloads: list[dict[str, object]] = []

    payload = deepcopy(base)
    payload["erp"]["components"]["P300"]["time_window_seconds"] = [0.6, 0.3]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["epoch_window_seconds"] = [0.8, -0.2]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["baseline_window_seconds"] = [0.0, -0.2]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["components"]["P300"]["time_window_seconds"] = [-0.3, 0.3]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["topography_times_seconds"] = [99.0]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["tfr"]["bands"]["theta"]["frequency_hz"] = [-1.0, 4.0]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["tfr"]["frequency_hz"] = [30.0, 3.0]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["tfr"]["epoch_window_seconds"] = [1.0, -1.0]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["tfr"]["baseline_window_seconds"] = [0.1, -0.1]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["conditions"]["target"]["event_codes"] = ["999"]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["conditions"]["target"]["event_codes"] = ["1"]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["reference_condition"] = "missing"
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["conditions"]["standard"]["role"] = "other"
    payload["conditions"]["target"]["role"] = "reference"
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["responses"]["correct"] = ["999"]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["tfr"]["conditions"] = ["missing"]
    invalid_payloads.append(payload)
    payload = deepcopy(base)
    payload["erp"]["aggregates"] = {"oddball": ["standard", "missing"]}
    invalid_payloads.append(payload)

    for payload in invalid_payloads:
        with pytest.raises(ValueError):
            ParadigmConfig.model_validate(payload)


def test_paradigm_registry_reports_invalid_files_and_unknown_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        ParadigmRegistry(tmp_path / "missing")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No paradigm"):
        ParadigmRegistry(empty)

    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid paradigm"):
        ParadigmRegistry(invalid)

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    payload = default_paradigm_registry().get("p300-oddball").model_dump_json()
    (duplicate / "one.json").write_text(payload, encoding="utf-8")
    (duplicate / "two.json").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate paradigm"):
        ParadigmRegistry(duplicate)

    registry = default_paradigm_registry()
    with pytest.raises(KeyError, match="Unknown EEG paradigm"):
        registry.get("missing")


def test_event_code_normalization_handles_common_eeg_labels_without_guessing() -> None:
    assert normalize_event_code(" Stimulus/S 21 ") == "21"
    assert normalize_event_code("Response/201") == "201"
    assert normalize_event_code("s 2") == "2"
    assert normalize_event_code("S201") == "201"
    assert normalize_event_code("S 202") == "202"
    assert normalize_event_code("square") == "square"
    assert normalize_event_code("rt") == "rt"
    assert normalize_event_code("status") == "status"
    assert normalize_event_code("S response") == "S response"
    assert normalize_event_code("Marker/custom") == "Marker/custom"


def test_event_mapping_applies_confirmed_condition_and_response_aliases() -> None:
    paradigm = default_paradigm_registry().get("p300-oddball")

    assert apply_event_mapping(paradigm, {}) is paradigm

    mapped = apply_event_mapping(
        paradigm,
        {
            "Stimulus/S 21": "target",
            "S 1": "standard",
            "Response/210": "correct_response",
            "Response/211": "error",
            "New Segment/": "boundary",
            "": "ignored",
            "S 99": "",
        },
    )

    assert mapped is not paradigm
    assert mapped.conditions["target"].event_codes[-1] == "21"
    assert mapped.conditions["standard"].event_codes.count("1") == 1
    assert mapped.responses.correct[-1] == "210"
    assert mapped.responses.incorrect[-1] == "211"
    assert mapped.responses.boundary[-1] == "New Segment/"
    assert "" not in mapped.events


def test_tfr_schema_requires_scientific_parameters_in_paradigm() -> None:
    payload = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    payload["tfr"]["cycles"] = [0.0, 0.5]
    with pytest.raises(ValueError, match="TFR cycles"):
        ParadigmConfig.model_validate(payload)
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        TfrInput.model_validate({"path": "artifacts/epochs.set", "channels": ["Pz"]})


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("erp", "baseline_window_seconds", [-0.3, -0.25], "ERP baseline window"),
        ("tfr", "summary_window_seconds", [0.8, 0.0], "TFR summary window"),
        ("tfr", "summary_window_seconds", [-0.9, 0.0], "outside the epoch window"),
    ],
)
def test_paradigm_rejects_out_of_protocol_time_windows(
    section: str,
    field: str,
    value: list[float],
    message: str,
) -> None:
    payload = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    payload[section][field] = value
    with pytest.raises(ValueError, match=message):
        ParadigmConfig.model_validate(payload)


def test_paradigm_rejects_out_of_range_band_and_unknown_erp_conditions() -> None:
    payload = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    payload["tfr"]["bands"]["theta"]["frequency_hz"] = [1.0, 7.0]
    with pytest.raises(ValueError, match="outside the configured frequency range"):
        ParadigmConfig.model_validate(payload)

    payload = default_paradigm_registry().get("p300-oddball").model_dump(mode="json")
    payload["erp"]["conditions"].append("ghost")
    with pytest.raises(ValueError, match="ERP references unknown conditions"):
        ParadigmConfig.model_validate(payload)

    payload = default_paradigm_registry().get("sub03-ui").model_dump(mode="json")
    payload["erp"]["conditions"].remove("correct_ui")
    with pytest.raises(ValueError, match="reference condition is not enabled"):
        ParadigmConfig.model_validate(payload)


def test_paradigm_catalog_and_run_selection_api(client: TestClient) -> None:
    catalog = client.get("/api/paradigms")
    assert catalog.status_code == 200
    assert {item["paradigm_id"] for item in catalog.json()} >= {
        "p300-oddball",
        "sub03-ui",
        "selective-visual-attention",
    }
    created = client.post(
        "/api/runs",
        json={
            "goal": "分析新的 oddball 数据",
            "constraints": {"paradigm_id": "p300-oddball"},
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["paradigm"]["name"] == "P300 Oddball"
    assert created.json()["run"]["goal"]["constraints"]["paradigm_id"] == "p300-oddball"

    attention = client.post(
        "/api/runs",
        json={
            "goal": "分析选择性视觉注意 EEG 数据",
            "constraints": {"paradigm_id": "selective-visual-attention"},
        },
    )
    assert attention.status_code == 201, attention.text
    assert attention.json()["paradigm"]["paradigm_id"] == "selective-visual-attention"
    assert attention.json()["paradigm"]["erp"]["reference_condition"] is None

    missing = client.post("/api/runs", json={"goal": "必须显式选择范式"})
    assert missing.status_code == 422
    assert "需要选择实验范式" in missing.text

    sub03 = client.post(
        "/api/runs",
        json={
            "goal": "显式运行原 UI 实验",
            "constraints": {"paradigm_id": "sub03-ui"},
        },
    )
    assert sub03.status_code == 201
    assert sub03.json()["run"]["goal"]["constraints"]["paradigm_id"] == "sub03-ui"

    invalid = client.post(
        "/api/runs",
        json={
            "goal": "不能静默套用未知实验",
            "constraints": {"paradigm_id": "not-a-real-paradigm"},
        },
    )
    assert invalid.status_code == 422
    assert "Unknown EEG paradigm" in invalid.text


def test_response_epoch_metadata_is_enabled_for_response_bearing_paradigms() -> None:
    registry = default_paradigm_registry()
    enabled = {
        item.paradigm_id for item in registry.list() if item.responses.attach_to_condition_epochs
    }
    assert enabled == {"selective-visual-attention", "sub03-ui"}


def test_p300_user_can_upload_and_parse_non_sub03_data(client: TestClient) -> None:
    created = client.post(
        "/api/runs",
        json={
            "goal": "上传并解析 P300 oddball",
            "constraints": {"paradigm_id": "p300-oddball"},
        },
    )
    run_id = created.json()["run"]["run_id"]
    output = BytesIO()
    savemat(
        output,
        {
            "data": np.zeros((3, 500)),
            "srate": 250,
            "channel_names": np.array(["Fz", "Cz", "Pz"], dtype=object),
            "units": "µV",
        },
    )
    uploaded = client.post(
        f"/api/runs/{run_id}/uploads",
        files={"files": ("new_oddball.mat", output.getvalue(), "application/octet-stream")},
    )
    assert uploaded.status_code == 200, uploaded.text
    file_id = uploaded.json()["files"][0]["file_id"]

    info = client.get("/api/eeg/info", params={"run_id": run_id, "file_id": file_id})

    assert info.status_code == 200, info.text
    assert info.json()["channel_names"] == ["Fz", "Cz", "Pz"]
    assert info.json()["sampling_rate"] == 250


@pytest.mark.asyncio
async def test_p300_recommendation_uses_selected_paradigm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="Generate a P300 analysis configuration",
            constraints=RunConstraints(paradigm_id="p300-oddball"),
        ),
        max_turns=20,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(run.run_id, "step_recommend", repository, workspace)
    tool = RecommendAnalysisConfigTool()

    async def inspection(_context: ToolContext, _path: str) -> dict[str, object]:
        return {
            "sampling_rate": 250.0,
            "channel_location_status": "complete",
            "reference": "average",
            "channel_names": ["Fz", "Cz", "Pz", "CPz"],
            "event_types": ["Stimulus/S 1", "S 2", "Response/10"],
        }

    monkeypatch.setattr(tool, "_inspection", inspection)
    output = await tool.execute(
        RecommendAnalysisConfigInput(
            path="uploads/new_oddball.set",
            analysis_goal="P300 ERP",
        ),
        context,
    )

    assert output.configuration.paradigm_id == "p300-oddball"
    assert output.configuration.event_mapping["2"] == "target"
    assert output.configuration.epoch_window_seconds.value == [-0.2, 0.8]
    assert output.configuration.erp_components["P300"]["roi_channels"] == ["Pz", "Cz", "CPz"]
    assert output.configuration.unresolved_requirements == []
    assert output.review.status == "pending"


@pytest.mark.asyncio
async def test_p300_behavior_and_erp_follow_selected_run_paradigm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="P300 oddball analysis",
            constraints=RunConstraints(paradigm_id="p300-oddball"),
        ),
        max_turns=30,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(
        run_id=run.run_id,
        step_id="step_p300",
        repository=repository,
        workspace=workspace,
    )
    workspace.artifact_path(run.run_id, "continuous.set").write_bytes(b"set")
    workspace.artifact_path(run.run_id, "epochs.set").write_bytes(b"set")

    raw = mne.io.RawArray(
        np.zeros((1, 1_000)),
        mne.create_info(["Pz"], 100, ch_types="eeg"),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations(
            onset=[1.0, 1.3, 3.0, 3.4],
            duration=[0.0] * 4,
            description=["S 1", "S 10", "S 2", "S 11"],
        )
    )
    monkeypatch.setattr(analysis, "_read_raw", lambda _source: raw.copy())
    behavior = await AnalyzeBehaviorTool().execute(
        BehaviorInput(path="artifacts/continuous.set", bootstrap_iterations=100),
        context,
    )

    channels = ["Fz", "Cz", "Pz", "CPz"]
    sfreq = 250.0
    data = np.zeros((12, len(channels), 251))
    codes = np.array([1] * 6 + [2] * 6)
    data[6:, channels.index("Pz"), 125:200] = 4e-6
    epochs = mne.EpochsArray(
        data,
        mne.create_info(channels, sfreq, ch_types="eeg"),
        events=np.column_stack([np.arange(12) * 300, np.zeros(12, dtype=int), codes]),
        event_id={"S 1": 1, "S 2": 2},
        tmin=-0.2,
        verbose="ERROR",
    )
    epochs.set_montage("standard_1020")
    monkeypatch.setattr(analysis.mne, "read_epochs_eeglab", lambda *_args, **_kwargs: epochs)
    monkeypatch.setattr(analysis, "_plot_topographies", lambda *_args, **_kwargs: None)
    erp = await AnalyzeErpWorkbenchTool().execute(
        ErpWorkbenchInput(
            path="artifacts/epochs.set",
        ),
        context,
    )

    assert behavior.result["paradigm_id"] == "p300-oddball"
    assert set(behavior.result["conditions"]) == {"standard", "target"}
    assert erp.result["paradigm_id"] == "p300-oddball"
    assert erp.result["reference_condition"] == "standard"
    assert erp.result["conditions"] == {"standard": 6, "target": 6}
    assert {row["component"] for row in erp.result["components"]} == {"P300"}
    assert all(row["reference"] == "standard" for row in erp.result["components"])
