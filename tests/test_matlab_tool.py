import asyncio
import json
from pathlib import Path

import pytest

from eeg_agent.domain import PermissionLevel, PlanAction, PlannerDecision, RunGoal
from eeg_agent.storage import Repository
from eeg_agent.tools import InspectEegDatasetTool, MatlabRunner, ToolContext
from eeg_agent.tools.matlab import (
    _posix_shell_environment,
    clean_rawdata_root_is_supported,
    clean_rawdata_version_at_least,
    matlab_process_argv,
)
from eeg_agent.workspace import WorkspaceManager


def test_matlab_version_and_argv_helpers_cover_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert clean_rawdata_version_at_least("2.9.1")
    assert clean_rawdata_version_at_least("2.9") is False
    assert clean_rawdata_version_at_least("unknown") is False
    exe = tmp_path / "matlab.exe"
    exe.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr("eeg_agent.tools.matlab.shutil.which", lambda _: None)
    assert matlab_process_argv(exe, "disp(1)")[-2:] == ["-batch", "disp(1)"]
    plain = tmp_path / "plain.exe"
    plain.write_bytes(b"MZ")
    assert matlab_process_argv(plain, "disp(2)") == [str(plain), "-batch", "disp(2)"]
    converted = _posix_shell_environment(
        {"PATH": "x", "EEG_AGENT_SAMPLE": "C:\\data\\file"},
        shell_executable="C:/Program Files/Git/usr/bin/sh.exe",
    )
    assert converted["EEG_AGENT_SAMPLE"].startswith("/c/")


def test_clean_rawdata_version_check_accepts_maintenance_and_newer_labels() -> None:
    assert clean_rawdata_version_at_least("2.91")
    assert clean_rawdata_version_at_least("2.9.1")
    assert clean_rawdata_version_at_least("2.11")
    assert not clean_rawdata_version_at_least("2.9")
    assert not clean_rawdata_version_at_least("unknown")


def test_clean_rawdata_root_requires_plugin_metadata(tmp_path: Path) -> None:
    root = tmp_path / "clean_rawdata"
    root.mkdir()
    assert not clean_rawdata_root_is_supported(root)
    (root / "pop_clean_rawdata.m").write_text("% fake", encoding="utf-8")
    assert not clean_rawdata_root_is_supported(root)
    (root / "eegplugin_clean_rawdata.m").write_text("vers = '2.9';", encoding="utf-8")
    assert not clean_rawdata_root_is_supported(root)
    (root / "eegplugin_clean_rawdata.m").write_text("vers = '2.11';", encoding="utf-8")
    assert clean_rawdata_root_is_supported(root)


@pytest.mark.asyncio
async def test_audited_matlab_tool_uses_fixed_entrypoint_and_registers_summary(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="检查 EEG"), max_turns=10, auto_allow_tools=set()
    )
    await repository.activate_skill(run.run_id, "eeglab-dataset-inspection")
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    source = workspace.upload_path(run.run_id, "sample.set")
    source.write_bytes(b"MATLAB fixture placeholder")

    capture = tmp_path / "capture.json"
    fake_matlab = tmp_path / "fake-matlab"
    summary = json.dumps(
        {
            "dataset_name": "sample",
            "file_format": "set",
            "sampling_rate": 500.0,
            "channel_count": 2,
            "channel_names": ["Fz", "Cz"],
            "point_count": 1000,
            "trial_count": 1,
            "time_min_seconds": 0.0,
            "time_max_seconds": 1.998,
            "duration_seconds": 2.0,
            "event_count": 2,
            "event_types": ["1", "2"],
            "declared_bad_channels": [],
            "reference": "average",
            "eeglab_version": "2026.0.0",
            "matlab_version": "R2025b",
            "warnings": [],
        },
        separators=(",", ":"),
    )
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'printf \'{"argv":"%s","input":"%s"}\' "$*" '
        '"$EEG_AGENT_EEG_INPUT" > "$EEG_AGENT_CAPTURE"\n'
        f"printf '%s' '{summary}' > \"$EEG_AGENT_EEG_OUTPUT\"\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    scripts_dir = tmp_path / "matlab"
    scripts_dir.mkdir()
    runner = MatlabRunner(
        executable=fake_matlab,
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts_dir,
        timeout_seconds=5,
        extra_environment={"EEG_AGENT_CAPTURE": str(capture)},
    )
    tool = InspectEegDatasetTool(runner)
    plan = PlannerDecision(
        reasoning_summary="Inspect with the audited EEGLAB entrypoint.",
        action=PlanAction.TOOL,
        tool_name="inspect_eeg_dataset",
        tool_input={"path": "uploads/sample.set"},
    )
    step = await repository.create_step(run.run_id, plan)

    output = await tool.execute(
        tool.input_model.model_validate(plan.tool_input),
        ToolContext(run.run_id, step.step_id, repository, workspace),
    )

    assert tool.spec.permission_level is PermissionLevel.CONFIRM
    assert output.model_dump()["sampling_rate"] == 500.0
    invocation = json.loads(capture.read_text(encoding="utf-8"))
    assert invocation["argv"] == (
        "-batch addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); eeg_agent_inspect_from_env"
    )
    assert invocation["input"].endswith("/uploads/sample.set")
    artifact = (await repository.list_artifacts(run.run_id))[0]
    assert artifact.relative_path == "artifacts/eeg_dataset_summary.json"


@pytest.mark.asyncio
async def test_brainvision_upload_requires_companion_files(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="检查 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    header = workspace.upload_path(run.run_id, "sample.vhdr")
    header.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "DataFile=sample.eeg\nMarkerFile=sample.vmrk\n",
        encoding="utf-8",
    )
    tool = InspectEegDatasetTool(
        MatlabRunner(
            executable=tmp_path / "missing-matlab",
            eeglab_root=tmp_path / "eeglab",
            scripts_dir=tmp_path / "matlab",
        )
    )

    with pytest.raises(ValueError, match="companion files"):
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/sample.vhdr"}),
            ToolContext(run.run_id, "step_test", repository, workspace),
        )


@pytest.mark.asyncio
async def test_matlab_runner_reports_process_and_output_failures(tmp_path: Path) -> None:
    source = tmp_path / "sample.set"
    source.write_bytes(b"fixture")
    scripts = tmp_path / "scripts"
    scripts.mkdir()

    failing = tmp_path / "failing-matlab"
    failing.write_text("#!/bin/sh\necho 'license unavailable' >&2\nexit 7\n", encoding="utf-8")
    failing.chmod(0o755)
    runner = MatlabRunner(
        executable=failing,
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts,
        timeout_seconds=2,
    )
    with pytest.raises(RuntimeError, match=r"code 7.*license unavailable"):
        await runner.inspect(source, tmp_path / "missing.json")

    invalid = tmp_path / "invalid-matlab"
    invalid.write_text(
        "#!/bin/sh\nprintf 'not json' > \"$EEG_AGENT_EEG_OUTPUT\"\n",
        encoding="utf-8",
    )
    invalid.chmod(0o755)
    runner = MatlabRunner(
        executable=invalid,
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts,
        timeout_seconds=2,
    )
    with pytest.raises(RuntimeError, match="invalid EEG summary"):
        await runner.inspect(source, tmp_path / "invalid.json")

    no_output = tmp_path / "no-output-matlab"
    no_output.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    no_output.chmod(0o755)
    runner = MatlabRunner(
        executable=no_output,
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts,
        timeout_seconds=2,
    )
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(RuntimeError, match="preprocessing result JSON"):
        await runner.preprocess(source, config, staging)

    missing_runner = MatlabRunner(
        executable=tmp_path / "missing-matlab",
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts,
        timeout_seconds=2,
    )
    with pytest.raises(RuntimeError, match="executable not found"):
        await missing_runner.inspect(source, tmp_path / "never.json")


@pytest.mark.asyncio
async def test_matlab_runner_streams_stdout_before_process_exit(tmp_path: Path) -> None:
    fake_matlab = tmp_path / "streaming-matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        "echo '[ICA] input channels=64 points=646200 sampling_rate_hz=250 max_iterations=512'\n"
        "sleep 1\n"
        'printf \'{"output_manifest":[]}\' > "$EEG_AGENT_WORKBENCH_RESULT"\n',
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    staging = tmp_path / "staging"
    staging.mkdir()
    config = staging / "config.json"
    config.write_text("{}", encoding="utf-8")
    runner = MatlabRunner(
        executable=fake_matlab,
        eeglab_root=tmp_path / "eeglab",
        scripts_dir=scripts,
        timeout_seconds=5,
    )
    first_line = asyncio.Event()
    streamed: list[str] = []

    async def capture(line: str) -> None:
        streamed.append(line)
        first_line.set()

    running = asyncio.create_task(
        runner.workbench("ica_fit", config, staging, output_callback=capture)
    )
    await asyncio.wait_for(first_line.wait(), timeout=0.8)
    assert not running.done()
    await running
    assert streamed[0].startswith("[ICA] input channels=64")


def test_workbench_event_normalizer_allocates_from_converted_string_shape() -> None:
    """Keep multi-character EEGLAB event labels scalar after string conversion."""

    script = (
        Path(__file__).resolve().parents[1] / "matlab" / "eeg_agent_workbench_from_env.m"
    ).read_text(encoding="utf-8")
    start = script.index("function value = normalize_event(raw)")
    end = script.index("function match = epoch_event_matches", start)
    normalize_event = script[start:end]

    conversion = normalize_event.index("rawValues = string(raw);")
    allocation = normalize_event.index("value = strings(size(rawValues));")
    assert conversion < allocation
    assert "value = strings(size(raw));" not in normalize_event


def test_workbench_epoch_latency_normalizer_handles_eeglab_cell_arrays() -> None:
    """Keep EEGLAB's cell-valued epoch event latencies usable for response metadata."""

    script = (
        Path(__file__).resolve().parents[1] / "matlab" / "eeg_agent_workbench_from_env.m"
    ).read_text(encoding="utf-8")
    attach_start = script.index("function epochs = attach_trial_metadata")
    helper_start = script.index("function values = numeric_event_latencies", attach_start)
    helper_end = script.index("function save_trial_table", helper_start)
    attach = script[attach_start:helper_start]
    helper = script[helper_start:helper_end]

    assert "numeric_event_latencies(" in attach
    assert "double(epochs.epoch(epochIndex).eventlatency)" not in attach
    assert "if iscell(raw)" in helper
    assert "item = raw{index};" in helper
    assert "values(index) = double(item);" in helper
    assert "numel(values) ~= expectedCount" in helper
    assert "any(~isfinite(values))" in helper
