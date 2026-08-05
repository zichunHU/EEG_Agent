import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eeg_agent.domain import Observation, ObservationStatus, PlanAction, PlannerDecision, RunGoal
from eeg_agent.storage import Repository
from eeg_agent.tools import MatlabRunner
from eeg_agent.tools.base import ToolContext
from eeg_agent.tools.preprocessing import (
    ContinuousPreprocessInput,
    ContinuousPreprocessOutput,
    MatlabContinuousPreprocessResult,
    PreprocessContinuousEegTool,
)
from eeg_agent.workspace import WorkspaceError, WorkspaceManager

_SET_SHA256 = "6ee0eb490ff832101cf82a3d387c35f29e4230be786978f7acf9e811febf6723"
_FDT_SHA256 = "c6c86208efe7d8fd17cff27acb9c075fc6b9fe9757a4058b6c73a180e6abeda5"
_PNG_SHA256 = "8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c"
_OUTPUT_MANIFEST = (
    '[{"name":"continuous_preprocessed.set","sha256":"'
    + _SET_SHA256
    + '","size_bytes":3},'
    + '{"name":"continuous_preprocessed.fdt","sha256":"'
    + _FDT_SHA256
    + '","size_bytes":3},'
    + '{"name":"pre_post_psd.png","sha256":"'
    + _PNG_SHA256
    + '","size_bytes":3},'
    + '{"name":"bad_channels_topography.png","sha256":"'
    + _PNG_SHA256
    + '","size_bytes":3}]'
)


def valid_preprocess_result(
    *, output_manifest: list[dict[str, object]] | None = None
) -> MatlabContinuousPreprocessResult:
    return MatlabContinuousPreprocessResult(
        source_format="set",
        sampling_rate=500,
        before_channel_count=5,
        after_cleaning_channel_count=4,
        removed_channels=[],
        interpolated_channels=[],
        reference="average",
        channel_location_status="complete",
        matlab_version="test",
        eeglab_version="test",
        clean_rawdata_version="2.91",
        output_manifest=output_manifest or [],
    )


async def record_successful_inspection(
    repository: Repository,
    run_id: str,
    path: str,
    *,
    channel_names: list[str] | None = None,
) -> None:
    step = await repository.create_step(
        run_id,
        PlannerDecision(
            reasoning_summary="数据集检查已完成。",
            action=PlanAction.TOOL,
            tool_name="inspect_eeg_dataset",
            tool_input={"path": path},
        ),
    )
    await repository.update_step(
        step.step_id,
        observation=Observation(
            status=ObservationStatus.SUCCESS,
            content={"channel_names": channel_names or ["Fp1", "Cz", "Pz", "Oz", "M1"]},
        ),
    )


def test_continuous_preprocess_profile_has_conservative_defaults() -> None:
    request = ContinuousPreprocessInput(path="uploads/resting.set")

    assert request.profile == "continuous-qc-v1"
    assert request.highpass_hz == 1.0
    assert request.lowpass_hz == 45.0
    assert request.reference_mode == "average"
    assert request.reference_channels == []
    assert request.flatline_max_seconds == 5.0
    assert request.channel_correlation_min == 0.8
    assert request.line_noise_criterion == 4.0


@pytest.mark.parametrize(
    "values",
    [
        {"highpass_hz": 0.49},
        {"lowpass_hz": 45.1},
        {"highpass_hz": 10.0, "lowpass_hz": 10.0},
        {"reference_mode": "channels"},
        {"reference_mode": "average", "reference_channels": ["M1"]},
        {"reference_mode": "channels", "reference_channels": [" "]},
        {"reference_mode": "channels", "reference_channels": ["M1", "M1"]},
    ],
)
def test_continuous_preprocess_rejects_invalid_or_ambiguous_config(
    values: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        ContinuousPreprocessInput(path="uploads/resting.set", **values)


def test_continuous_preprocess_accepts_named_reference_channels() -> None:
    request = ContinuousPreprocessInput(
        path="uploads/resting.set",
        reference_mode="channels",
        reference_channels=["M1", "M2"],
    )

    assert request.reference_channels == ["M1", "M2"]


def test_preprocess_runtime_rejects_nyquist_bad_reference_and_insufficient_channels() -> None:
    result = MatlabContinuousPreprocessResult(
        source_format="set",
        sampling_rate=90,
        before_channel_count=5,
        after_cleaning_channel_count=3,
        removed_channels=["M1"],
        interpolated_channels=["M1"],
        reference="channels:M1",
        channel_location_status="complete",
        matlab_version="test",
        eeglab_version="test",
        clean_rawdata_version="2.9",
    )
    named_reference = ContinuousPreprocessInput(
        path="uploads/resting.set",
        reference_mode="channels",
        reference_channels=["M1"],
    )

    with pytest.raises(WorkspaceError, match="Nyquist"):
        PreprocessContinuousEegTool._validate_nyquist(named_reference, result)
    with pytest.raises(WorkspaceError, match="Fewer than four"):
        PreprocessContinuousEegTool._validate_result(named_reference, result)

    valid_count = result.model_copy(update={"after_cleaning_channel_count": 4})
    with pytest.raises(WorkspaceError, match=r"Clean Rawdata 2\.91"):
        PreprocessContinuousEegTool._validate_result(named_reference, valid_count)

    valid_plugin = valid_count.model_copy(update={"clean_rawdata_version": "2.11"})
    with pytest.raises(WorkspaceError, match="requested reference channel"):
        PreprocessContinuousEegTool._validate_result(named_reference, valid_plugin)


def test_preprocess_source_bundle_rejects_unsafe_companions_and_confined_brainvision(
    tmp_path: Path,
) -> None:
    with pytest.raises(WorkspaceError, match="does not exist"):
        PreprocessContinuousEegTool._validate_source(tmp_path / "missing.set")
    unsupported = tmp_path / "source.csv"
    unsupported.write_text("not EEG", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="Only EEGLAB"):
        PreprocessContinuousEegTool._validate_source(unsupported)

    source = tmp_path / "source.set"
    source.write_bytes(b"set")
    with pytest.raises(WorkspaceError, match="FDT companion is missing"):
        PreprocessContinuousEegTool._source_bundle(source)
    outside = tmp_path / "outside.fdt"
    outside.write_bytes(b"fdt")
    try:
        source.with_suffix(".fdt").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symbolic-link privilege is unavailable: {exc}")
    with pytest.raises(WorkspaceError, match="FDT companion"):
        PreprocessContinuousEegTool._source_bundle(source)

    header = tmp_path / "source.vhdr"
    header.write_text("DataFile=source.eeg\nMarkerFile=source.vmrk\n", encoding="utf-8")
    (tmp_path / "source.eeg").write_bytes(b"eeg")
    (tmp_path / "source.vmrk").write_text("marker", encoding="utf-8")
    assert PreprocessContinuousEegTool._source_bundle(header) == [
        header,
        tmp_path / "source.eeg",
        tmp_path / "source.vmrk",
    ]

    escaping = tmp_path / "escaping.vhdr"
    escaping.write_text("DataFile=../outside.eeg\nMarkerFile=source.vmrk\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="missing or unsafe"):
        PreprocessContinuousEegTool._source_bundle(escaping)

    named_reference = ContinuousPreprocessInput(
        path="uploads/source.set", reference_mode="channels", reference_channels=["M1"]
    )
    with pytest.raises(WorkspaceError, match="usable channel labels"):
        PreprocessContinuousEegTool._validate_reference_channels(
            named_reference, {"channel_names": "M1"}
        )


@pytest.mark.asyncio
async def test_preprocess_rejects_invalid_control_json_and_unexpected_staging_files(
    tmp_path: Path,
) -> None:
    tool = PreprocessContinuousEegTool(
        MatlabRunner(executable=tmp_path / "matlab", eeglab_root=None, scripts_dir=tmp_path)
    )
    invalid_result = tmp_path / "preprocess_result.json"
    invalid_result.write_text("not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid preprocessing result"):
        await tool._read_result(invalid_result)

    staging = tmp_path / "staging"
    staging.mkdir()
    for name in {
        *tool._output_files,
        tool._config_name,
        tool._result_name,
    }:
        (staging / name).write_text("fixture", encoding="utf-8")
    (staging / "unexpected.txt").write_text("fixture", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected staging files"):
        tool._validate_staging(staging, valid_preprocess_result())

    (staging / "unexpected.txt").unlink()
    wrong_manifest = [
        {"name": name, "sha256": "0" * 64, "size_bytes": 7} for name in sorted(tool._output_files)
    ]
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        tool._validate_staging(staging, valid_preprocess_result(output_manifest=wrong_manifest))

    artifact = tmp_path / "artifact.md"
    await tool._write_new_text(artifact, "first")
    with pytest.raises(WorkspaceError, match="Artifact already exists"):
        await tool._write_new_text(artifact, "second")


@pytest.mark.asyncio
async def test_matlab_runner_uses_fixed_continuous_preprocess_entrypoint(
    tmp_path: Path,
) -> None:
    source = tmp_path / "resting.set"
    source.write_bytes(b"source")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    capture = tmp_path / "capture.json"
    fake_matlab = tmp_path / "fake-matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'printf \'{"argv":"%s","config":"%s","staging":"%s"}\' "$*" '
        '"$EEG_AGENT_PREPROCESS_CONFIG" "$EEG_AGENT_PREPROCESS_STAGING" '
        '> "$EEG_AGENT_CAPTURE"\n'
        "printf '{}' > \"$EEG_AGENT_PREPROCESS_RESULT\"\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    runner = MatlabRunner(
        executable=fake_matlab,
        eeglab_root=tmp_path / "eeglab",
        clean_rawdata_root=tmp_path / "clean_rawdata",
        scripts_dir=tmp_path / "matlab",
        timeout_seconds=5,
        extra_environment={"EEG_AGENT_CAPTURE": str(capture)},
    )

    await runner.preprocess(source, config, staging)

    invocation = json.loads(capture.read_text(encoding="utf-8"))
    assert invocation["argv"] == (
        "-batch addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); "
        "eeg_agent_preprocess_continuous_from_env"
    )
    assert invocation["config"].replace("\\", "/").endswith("/config.json")
    assert invocation["staging"].replace("\\", "/").endswith("/staging")


@pytest.mark.asyncio
async def test_preprocess_tool_publishes_immutable_artifact_bundle(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    source = workspace.upload_path(run.run_id, "resting.set")
    source.write_bytes(b"original dataset")
    source.with_suffix(".fdt").write_bytes(b"original data")
    await record_successful_inspection(repository, run.run_id, "uploads/resting.set")
    fake_matlab = tmp_path / "fake-matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'stage="$EEG_AGENT_PREPROCESS_STAGING"\n'
        'printf set > "$stage/continuous_preprocessed.set"\n'
        'printf fdt > "$stage/continuous_preprocessed.fdt"\n'
        'printf png > "$stage/pre_post_psd.png"\n'
        'printf png > "$stage/bad_channels_topography.png"\n'
        "cat > \"$EEG_AGENT_PREPROCESS_RESULT\" <<'JSON'\n"
        '{"source_format":"set","sampling_rate":500,"before_channel_count":5,'
        '"after_cleaning_channel_count":4,"removed_channels":["Fp1"],'
        '"interpolated_channels":["Fp1"],"reference":"average",'
        '"channel_location_status":"complete","matlab_version":"R2025b",'
        '"eeglab_version":"2026.0.0","clean_rawdata_version":"2.91",'
        '"output_manifest":' + _OUTPUT_MANIFEST + "}\n"
        "JSON\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    tool = PreprocessContinuousEegTool(
        MatlabRunner(
            executable=fake_matlab,
            eeglab_root=tmp_path / "eeglab",
            scripts_dir=tmp_path / "matlab",
            clean_rawdata_root=tmp_path / "clean_rawdata",
            timeout_seconds=5,
        )
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="预处理已确认。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set"},
        ),
    )

    output = ContinuousPreprocessOutput.model_validate(
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/resting.set"}),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )
    )

    assert source.read_bytes() == b"original dataset"
    assert output.removed_channels == ["Fp1"]
    assert len(output.artifacts) == 6
    paths = {artifact.path for artifact in output.artifacts}
    assert f"artifacts/{step.step_id}_continuous_preprocessed.set" in paths
    assert f"artifacts/{step.step_id}_continuous_preprocessing.md" in paths
    assert {
        artifact.relative_path for artifact in await repository.list_artifacts(run.run_id)
    } == paths

    second_step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="为同一 Run 生成第二个派生版本。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set"},
        ),
    )
    second_output = ContinuousPreprocessOutput.model_validate(
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/resting.set"}),
            ToolContext(run.run_id, second_step.step_id, repository, workspace),
        )
    )
    second_paths = {artifact.path for artifact in second_output.artifacts}
    assert paths.isdisjoint(second_paths)
    assert len(await repository.list_artifacts(run.run_id)) == 12


@pytest.mark.asyncio
async def test_preprocess_rejects_execution_without_matching_successful_inspection(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    source = workspace.upload_path(run.run_id, "resting.set")
    source.write_bytes(b"source")
    tool = PreprocessContinuousEegTool(
        MatlabRunner(
            executable=tmp_path / "not-invoked",
            eeglab_root=None,
            scripts_dir=tmp_path / "matlab",
        )
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="尝试跳过检查。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set"},
        ),
    )

    with pytest.raises(ValueError, match="successful inspect_eeg_dataset"):
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/resting.set"}),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )


@pytest.mark.asyncio
async def test_preprocess_rejects_named_reference_not_in_inspection(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    source = workspace.upload_path(run.run_id, "resting.set")
    source.write_bytes(b"source")
    await record_successful_inspection(
        repository, run.run_id, "uploads/resting.set", channel_names=["Cz", "Pz"]
    )
    tool = PreprocessContinuousEegTool(
        MatlabRunner(
            executable=tmp_path / "not-invoked",
            eeglab_root=None,
            scripts_dir=tmp_path / "matlab",
        )
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="使用指定参考。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set", "reference_mode": "channels"},
        ),
    )

    with pytest.raises(ValueError, match="not in the inspected dataset: M1"):
        await tool.execute(
            tool.input_model.model_validate(
                {
                    "path": "uploads/resting.set",
                    "reference_mode": "channels",
                    "reference_channels": ["M1"],
                }
            ),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )


@pytest.mark.asyncio
async def test_preprocess_discards_outputs_when_source_is_modified(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    source = workspace.upload_path(run.run_id, "resting.set")
    source.write_bytes(b"original")
    source.with_suffix(".fdt").write_bytes(b"original data")
    await record_successful_inspection(repository, run.run_id, "uploads/resting.set")
    fake_matlab = tmp_path / "mutating-matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'printf changed > "$EEG_AGENT_EEG_INPUT"\n'
        'printf set > "$EEG_AGENT_PREPROCESS_STAGING/continuous_preprocessed.set"\n'
        'printf fdt > "$EEG_AGENT_PREPROCESS_STAGING/continuous_preprocessed.fdt"\n'
        'printf png > "$EEG_AGENT_PREPROCESS_STAGING/pre_post_psd.png"\n'
        'printf png > "$EEG_AGENT_PREPROCESS_STAGING/bad_channels_topography.png"\n'
        "cat > \"$EEG_AGENT_PREPROCESS_RESULT\" <<'JSON'\n"
        '{"source_format":"set","sampling_rate":500,"before_channel_count":5,'
        '"after_cleaning_channel_count":4,"removed_channels":[],"interpolated_channels":[],'
        '"reference":"average","channel_location_status":"complete",'
        '"matlab_version":"test","eeglab_version":"test","clean_rawdata_version":"2.91",'
        '"output_manifest":' + _OUTPUT_MANIFEST + "}\n"
        "JSON\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    tool = PreprocessContinuousEegTool(
        MatlabRunner(
            executable=fake_matlab,
            eeglab_root=tmp_path / "eeglab",
            scripts_dir=tmp_path / "matlab",
            clean_rawdata_root=tmp_path / "clean_rawdata",
        )
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="运行固定入口。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set"},
        ),
    )

    with pytest.raises(ValueError, match="modified an uploaded source"):
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/resting.set"}),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )

    assert await repository.list_artifacts(run.run_id) == []
    assert list((workspace.run_dir(run.run_id) / "staging").iterdir()) == []


@pytest.mark.asyncio
async def test_preprocess_rejects_symlink_outputs_and_cleans_staging(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    source = workspace.upload_path(run.run_id, "resting.set")
    source.write_bytes(b"source")
    source.with_suffix(".fdt").write_bytes(b"original data")
    await record_successful_inspection(repository, run.run_id, "uploads/resting.set")
    fake_matlab = tmp_path / "unsafe-matlab"
    fake_matlab.write_text(
        "#!/bin/sh\n"
        'printf set > "$EEG_AGENT_PREPROCESS_STAGING/continuous_preprocessed.set"\n'
        'printf fdt > "$EEG_AGENT_PREPROCESS_STAGING/continuous_preprocessed.fdt"\n'
        'ln -s continuous_preprocessed.set "$EEG_AGENT_PREPROCESS_STAGING/pre_post_psd.png"\n'
        'printf png > "$EEG_AGENT_PREPROCESS_STAGING/bad_channels_topography.png"\n'
        "cat > \"$EEG_AGENT_PREPROCESS_RESULT\" <<'JSON'\n"
        '{"source_format":"set","sampling_rate":500,"before_channel_count":5,'
        '"after_cleaning_channel_count":4,"removed_channels":[],"interpolated_channels":[],'
        '"reference":"average","channel_location_status":"complete",'
        '"matlab_version":"test","eeglab_version":"test","clean_rawdata_version":"2.91",'
        '"output_manifest":' + _OUTPUT_MANIFEST + "}\n"
        "JSON\n",
        encoding="utf-8",
    )
    fake_matlab.chmod(0o755)
    tool = PreprocessContinuousEegTool(
        MatlabRunner(
            executable=fake_matlab,
            eeglab_root=tmp_path / "eeglab",
            scripts_dir=tmp_path / "matlab",
            clean_rawdata_root=tmp_path / "clean_rawdata",
        )
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="运行固定入口。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/resting.set"},
        ),
    )

    with pytest.raises(RuntimeError, match=r"missing or unsafe|manifest mismatch"):
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/resting.set"}),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )

    assert await repository.list_artifacts(run.run_id) == []
    assert list((workspace.run_dir(run.run_id) / "staging").iterdir()) == []
