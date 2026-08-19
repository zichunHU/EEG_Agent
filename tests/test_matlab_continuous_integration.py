"""Opt-in integration coverage for the real audited MATLAB preprocessing boundary."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from eeg_agent.domain import Observation, ObservationStatus, PlanAction, PlannerDecision, RunGoal
from eeg_agent.storage import Repository
from eeg_agent.tools import InspectEegDatasetTool, MatlabRunner
from eeg_agent.tools.base import ToolContext
from eeg_agent.tools.matlab import EegDatasetSummary
from eeg_agent.tools.preprocessing import ContinuousPreprocessOutput, PreprocessContinuousEegTool
from eeg_agent.workspace import WorkspaceManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configured_matlab_paths() -> tuple[Path, Path, Path] | None:
    executable = Path(os.environ.get("EEG_AGENT_MATLAB_EXECUTABLE", ""))
    eeglab_root = Path(os.environ.get("EEG_AGENT_EEGLAB_ROOT", ""))
    clean_rawdata_root = Path(
        os.environ.get(
            "EEG_AGENT_CLEAN_RAWDATA_ROOT",
            os.environ.get("EEG_AGENT_CLEANRAWDATA_ROOT", ""),
        )
    )
    if not (
        executable.is_file()
        and (eeglab_root / "eeglab.m").is_file()
        and (clean_rawdata_root / "pop_clean_rawdata.m").is_file()
    ):
        return None
    return executable, eeglab_root, clean_rawdata_root


@pytest.mark.matlab
@pytest.mark.asyncio
async def test_real_continuous_preprocessing_generates_qc_artifacts(tmp_path: Path) -> None:
    """Use a synthetic flatline channel to exercise filtering, cleaning, interpolation, and QC."""

    if os.environ.get("EEG_AGENT_RUN_MATLAB_INTEGRATION") != "1":
        pytest.skip("set EEG_AGENT_RUN_MATLAB_INTEGRATION=1 to run licensed MATLAB integration")
    paths = configured_matlab_paths()
    if paths is None:
        pytest.skip("MATLAB, EEGLAB, or Clean Rawdata is not configured for integration testing")
    executable, eeglab_root, clean_rawdata_root = paths

    scripts = tmp_path / "fixture-script"
    scripts.mkdir()
    fixture_script = scripts / "eeg_agent_make_fixture_from_env.m"
    fixture_script.write_text(
        """function eeg_agent_make_fixture_from_env
root = getenv('EEG_AGENT_EEGLAB_ROOT');
output = getenv('EEG_AGENT_FIXTURE_OUTPUT');
addpath(root);
eeglab('nogui');
rng(7);
EEG = eeg_emptyset;
EEG.data = randn(5, 2000);
EEG.data(1, :) = 0;
EEG.srate = 250;
EEG.nbchan = 5;
EEG.pnts = 2000;
EEG.trials = 1;
EEG.xmin = 0;
EEG.xmax = (EEG.pnts - 1) / EEG.srate;
labels = {'Fp1', 'Cz', 'Pz', 'Oz', 'M1'};
xyz = [-0.6 0.7 0.4; 0 0 1; 0 -0.7 0.5; 0 -1 0; -0.8 0 0.2];
for index = 1:5
    EEG.chanlocs(index).labels = labels{index};
    EEG.chanlocs(index).X = xyz(index, 1);
    EEG.chanlocs(index).Y = xyz(index, 2);
    EEG.chanlocs(index).Z = xyz(index, 3);
end
EEG.setname = 'synthetic_continuous';
EEG = eeg_checkset(EEG);
pop_saveset(EEG, 'filename', 'synthetic.set', 'filepath', output, 'savemode', 'twofiles');
end
""",
        encoding="utf-8",
    )
    fixture_output = tmp_path / "fixture"
    fixture_output.mkdir()
    environment = os.environ.copy()
    environment.update(
        {
            "EEG_AGENT_EEGLAB_ROOT": str(eeglab_root),
            "EEG_AGENT_FIXTURE_OUTPUT": str(fixture_output),
            "EEG_AGENT_TEST_SCRIPTS": str(scripts),
        }
    )
    process = await asyncio.create_subprocess_exec(
        str(executable),
        "-batch",
        "addpath(getenv('EEG_AGENT_TEST_SCRIPTS')); eeg_agent_make_fixture_from_env",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=environment,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=120)
    assert process.returncode == 0, (stderr or stdout).decode("utf-8", errors="replace")

    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="预处理合成连续 EEG"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    source = workspace.upload_path(run.run_id, "synthetic.set")
    shutil.copyfile(fixture_output / "synthetic.set", source)
    shutil.copyfile(fixture_output / "synthetic.fdt", source.with_suffix(".fdt"))
    runner = MatlabRunner(
        executable=executable,
        eeglab_root=eeglab_root,
        clean_rawdata_root=clean_rawdata_root,
        scripts_dir=PROJECT_ROOT / "matlab",
        timeout_seconds=120,
    )
    inspection_tool = InspectEegDatasetTool(runner)
    await repository.activate_skill(run.run_id, "eeglab-dataset-inspection")
    inspection_step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="检查合成输入。",
            action=PlanAction.TOOL,
            tool_name="inspect_eeg_dataset",
            tool_input={"path": "uploads/synthetic.set"},
        ),
    )
    inspection = EegDatasetSummary.model_validate(
        await inspection_tool.execute(
            inspection_tool.input_model.model_validate(inspection_step.plan.tool_input),
            ToolContext(run.run_id, inspection_step.step_id, repository, workspace),
        )
    )
    assert inspection.channel_location_status == "complete"
    await repository.update_step(
        inspection_step.step_id,
        observation=Observation(
            status=ObservationStatus.SUCCESS,
            content=inspection.model_dump(mode="json"),
        ),
    )

    await repository.activate_skill(run.run_id, "eeglab-continuous-preprocessing")
    preprocessing_tool = PreprocessContinuousEegTool(runner)
    preprocessing_step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="运行受控连续预处理。",
            action=PlanAction.TOOL,
            tool_name="preprocess_continuous_eeg",
            tool_input={"path": "uploads/synthetic.set"},
        ),
    )
    output = ContinuousPreprocessOutput.model_validate(
        await preprocessing_tool.execute(
            preprocessing_tool.input_model.model_validate(preprocessing_step.plan.tool_input),
            ToolContext(run.run_id, preprocessing_step.step_id, repository, workspace),
        )
    )

    assert "Fp1" in output.removed_channels
    assert "Fp1" in output.interpolated_channels
    assert output.reference == "average"
    assert len(output.artifacts) == 6
    artifact_paths = {artifact.path for artifact in output.artifacts}
    assert any(path.endswith("_preprocessed.set") for path in artifact_paths)
    assert any(path.endswith("_preprocessed.fdt") for path in artifact_paths)
    assert any(path.endswith("_pre_post_psd.png") for path in artifact_paths)
    assert any(path.endswith("_bad_channels_topography.png") for path in artifact_paths)
    assert any(path.endswith("_preprocessing.json") for path in artifact_paths)
    assert any(path.endswith("_preprocessing.md") for path in artifact_paths)
    for artifact in output.artifacts:
        assert workspace.resolve_relative(run.run_id, artifact.path).stat().st_size > 0
