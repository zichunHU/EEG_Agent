from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import mne  # type: ignore[import-untyped]
import numpy as np
import pytest
from pydantic import ValidationError

from eeg_agent.domain import PlanAction, PlannerDecision, RunGoal
from eeg_agent.storage import Repository
from eeg_agent.tools import ErpAnalysisTool, ToolContext
from eeg_agent.tools.erp import ErpAnalysisInput, ErpAnalysisOutput
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


@pytest.mark.asyncio
async def test_erp_tool_computes_real_average_and_registers_artifacts(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="计算 target 事件的 ERP"),
        max_turns=10,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    source = workspace.upload_path(run.run_id, "sample_raw.fif")

    sampling_rate = 100.0
    times = np.arange(400, dtype=np.float64) / sampling_rate
    data = np.vstack(
        [
            np.sin(2 * np.pi * 10 * times) * 1e-6,
            np.cos(2 * np.pi * 6 * times) * 2e-6,
        ]
    )
    info = mne.create_info(["Fz", "Cz"], sampling_rate, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=[0.5, 1.5, 2.5],
            duration=[0.0, 0.0, 0.0],
            description=["target", "target", "target"],
        )
    )
    raw.save(source, overwrite=True, verbose="ERROR")
    raw.close()

    tool = ErpAnalysisTool()
    plan = PlannerDecision(
        reasoning_summary="Compute a real event-locked average.",
        action=PlanAction.TOOL,
        tool_name=tool.spec.name,
        tool_input={
            "path": "uploads/sample_raw.fif",
            "event_type": "target",
            "channel": "Cz",
            "epoch_start_seconds": -0.2,
            "epoch_end_seconds": 0.8,
            "baseline_start_seconds": -0.2,
            "baseline_end_seconds": 0.0,
            "peak_start_seconds": 0.25,
            "peak_end_seconds": 0.5,
        },
    )
    step = await repository.create_step(run.run_id, plan)

    output = cast(
        ErpAnalysisOutput,
        await tool.execute(
            tool.input_model.model_validate(plan.tool_input),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        ),
    )

    assert output.event_type == "target"
    assert output.channel == "Cz"
    assert output.detected_events == 3
    assert output.accepted_epochs == 3
    assert output.rejected_epochs == 0
    assert output.epoch_window_ms == [-200.0, 800.0]
    assert output.baseline_window_ms == [-200.0, 0.0]
    assert np.isfinite(output.latency)
    assert np.isfinite(output.amplitude)

    artifacts = await repository.list_artifacts(run.run_id)
    assert {artifact.relative_path for artifact in artifacts} == {
        "artifacts/erp_plot.png",
        "artifacts/erp_report.md",
        "artifacts/erp_result.json",
    }
    for artifact in artifacts:
        path = workspace.resolve_relative(run.run_id, artifact.relative_path)
        assert path.stat().st_size == artifact.size_bytes
        assert len(artifact.sha256) == 64


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"epoch_start_seconds": 0.0, "epoch_end_seconds": -0.1},
            "epoch_end_seconds",
        ),
        (
            {"baseline_start_seconds": -0.1, "baseline_end_seconds": 0.9},
            "Baseline window",
        ),
        (
            {"peak_start_seconds": -0.1, "peak_end_seconds": 0.9},
            "Peak window",
        ),
    ],
)
def test_erp_input_rejects_invalid_windows(
    overrides: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        ErpAnalysisInput(path="uploads/sample.fif", **overrides)


@pytest.mark.asyncio
async def test_erp_tool_rejects_missing_unsupported_and_existing_outputs(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="验证 ERP 输入边界"),
        max_turns=10,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(run.run_id, "step_test", repository, workspace)
    tool = ErpAnalysisTool()

    with pytest.raises(WorkspaceError, match="does not exist"):
        await tool.execute(ErpAnalysisInput(path="uploads/missing.fif"), context)

    unsupported = workspace.upload_path(run.run_id, "notes.txt")
    unsupported.write_text("not EEG", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="supports EEG files"):
        await tool.execute(ErpAnalysisInput(path="uploads/notes.txt"), context)

    source = workspace.upload_path(run.run_id, "sample.fif")
    source.write_bytes(b"fixture")
    workspace.artifact_path(run.run_id, "erp_result.json").write_text(
        "{}",
        encoding="utf-8",
    )
    with pytest.raises(WorkspaceError, match="already exist"):
        await tool.execute(ErpAnalysisInput(path="uploads/sample.fif"), context)


def test_erp_event_and_channel_selection_boundaries() -> None:
    events = np.array([[0, 0, 2], [100, 0, 2], [200, 0, 1]], dtype=np.int_)
    assert ErpAnalysisTool._select_event({"rare": 1, "common": 2}, events, None) == (
        "common",
        2,
    )
    assert ErpAnalysisTool._select_event({"rare": 1}, events, "RARE") == ("rare", 1)
    with pytest.raises(WorkspaceError, match="Unknown event type"):
        ErpAnalysisTool._select_event({"rare": 1}, events, "missing")
    with pytest.raises(WorkspaceError, match="No usable event markers"):
        ErpAnalysisTool._select_event(
            {"rare": 1},
            np.array([[0, 0, 2]], dtype=np.int_),
            None,
        )

    preferred = SimpleNamespace(ch_names=["Fz", "Pz"])
    assert ErpAnalysisTool._select_channel(preferred, None) == "Pz"
    assert ErpAnalysisTool._select_channel(preferred, "fz") == "Fz"
    with pytest.raises(WorkspaceError, match="Unknown ERP channel"):
        ErpAnalysisTool._select_channel(preferred, "Cz")

    eeg_only = SimpleNamespace(
        ch_names=["Oz"],
        info=mne.create_info(["Oz"], 100.0, ch_types="eeg"),
    )
    assert ErpAnalysisTool._select_channel(eeg_only, None) == "Oz"
    stim_only = SimpleNamespace(
        ch_names=["STI"],
        info=mne.create_info(["STI"], 100.0, ch_types="stim"),
    )
    with pytest.raises(WorkspaceError, match="No EEG channel"):
        ErpAnalysisTool._select_channel(stim_only, None)
