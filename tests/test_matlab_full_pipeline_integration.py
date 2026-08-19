"""Opt-in real MATLAB validation for the complete immutable EEG stage chain."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from eeg_agent.domain import ReviewDecisionInput, ReviewKind, ReviewRequest, RunConstraints, RunGoal
from eeg_agent.domain.models import utc_now
from eeg_agent.storage import Repository
from eeg_agent.tools.analysis import (
    AnalyzeErpWorkbenchTool,
    AnalyzeTfrTool,
    ErpWorkbenchInput,
    TfrInput,
)
from eeg_agent.tools.base import ToolContext
from eeg_agent.tools.matlab import MatlabRunner
from eeg_agent.tools.staged import (
    ApplyContinuousPreprocessingTool,
    ApplyEpochDecisionTool,
    ApplyEpochInput,
    ApplyIcaDecisionTool,
    ApplyIcaInput,
    ApplyRecordingPlanTool,
    ContinuousApplyInput,
    EpochProposalInput,
    FitIcaInput,
    FitIcaTool,
    ProposeEpochsTool,
    RecordingPlanInput,
)
from eeg_agent.tools.workbench import _canonical_hash
from eeg_agent.workspace import WorkspaceManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _configured_matlab() -> tuple[Path, Path, Path] | None:
    executable = Path(os.environ.get("EEG_AGENT_MATLAB_EXECUTABLE", ""))
    eeglab = Path(os.environ.get("EEG_AGENT_EEGLAB_ROOT", ""))
    clean_rawdata = Path(
        os.environ.get(
            "EEG_AGENT_CLEAN_RAWDATA_ROOT",
            os.environ.get("EEG_AGENT_CLEANRAWDATA_ROOT", ""),
        )
    )
    if not (
        executable.is_file()
        and (eeglab / "eeglab.m").is_file()
        and (clean_rawdata / "pop_clean_rawdata.m").is_file()
    ):
        return None
    return executable, eeglab, clean_rawdata


async def _approve(repository: Repository, review: ReviewRequest) -> ReviewRequest:
    return await repository.decide_review(
        review.review_id,
        ReviewDecisionInput(
            decision="approve",
            proposal_hash=review.proposal_hash,
            selected_candidate_ids=[],
        ),
    )


@pytest.mark.matlab
@pytest.mark.asyncio
async def test_real_matlab_recording_to_erp_tfr_pipeline(tmp_path: Path) -> None:
    """Run only when a licensed MATLAB+EEGLAB+ICLabel environment is explicitly enabled."""

    if os.environ.get("MATLAB_AVAILABLE", "").lower() != "true":
        pytest.skip("set MATLAB_AVAILABLE=true to run the real MATLAB full-pipeline test")
    configured = _configured_matlab()
    if configured is None:
        pytest.skip("MATLAB, EEGLAB, and Clean Rawdata paths must be configured")
    executable, eeglab_root, clean_rawdata_root = configured

    scripts = tmp_path / "fixture-script"
    scripts.mkdir()
    fixture_script = scripts / "eeg_agent_make_p300_fixture_from_env.m"
    fixture_script.write_text(
        """function eeg_agent_make_p300_fixture_from_env
addpath(getenv('EEG_AGENT_EEGLAB_ROOT'));
eeglab('nogui');
rng(20260604);
EEG = eeg_emptyset;
EEG.srate = 250;
EEG.nbchan = 6;
EEG.pnts = 20000;
EEG.trials = 1;
EEG.xmin = 0;
EEG.xmax = (EEG.pnts - 1) / EEG.srate;
EEG.data = randn(EEG.nbchan, EEG.pnts) * 5;
labels = {'Fz', 'Cz', 'Pz', 'CPz', 'P3', 'P4'};
for index = 1:numel(labels), EEG.chanlocs(index).labels = labels{index}; end
EEG = pop_chanedit(EEG, 'lookup', fullfile(fileparts(which('eeglab')), ...
    'plugins', 'dipfit', 'standard_BEM', 'elec', 'standard_1005.elc'));
eventIndex = 0;
for latency = 750:750:18750
    eventIndex = eventIndex + 1;
    if mod(eventIndex, 5) == 0
        EEG.event(eventIndex).type = '2';
    else
        EEG.event(eventIndex).type = '1';
    end
    EEG.event(eventIndex).latency = latency;
    EEG.event(eventIndex).duration = 0;
end
EEG.setname = 'synthetic_p300';
EEG = eeg_checkset(EEG, 'eventconsistency');
pop_saveset(EEG, 'filename', 'synthetic_p300.set', ...
    'filepath', getenv('EEG_AGENT_FIXTURE_OUTPUT'), 'savemode', 'twofiles');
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
        "addpath(getenv('EEG_AGENT_TEST_SCRIPTS')); eeg_agent_make_p300_fixture_from_env",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=environment,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=300)
    assert process.returncode == 0, (stderr or stdout).decode("utf-8", errors="replace")

    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="real P300 full pipeline",
            constraints=RunConstraints(paradigm_id="p300-oddball"),
        ),
        max_turns=40,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    source = workspace.upload_path(run.run_id, "synthetic_p300.set")
    shutil.copyfile(fixture_output / "synthetic_p300.set", source)
    shutil.copyfile(fixture_output / "synthetic_p300.fdt", source.with_suffix(".fdt"))
    context = ToolContext(run.run_id, "step_real_matlab", repository, workspace)
    runner = MatlabRunner(
        executable=executable,
        eeglab_root=eeglab_root,
        clean_rawdata_root=clean_rawdata_root,
        scripts_dir=PROJECT_ROOT / "matlab",
        timeout_seconds=7200,
    )

    recording_tool = ApplyRecordingPlanTool(runner)
    recording_proposal = await recording_tool.execute(
        RecordingPlanInput(paths=["uploads/synthetic_p300.set"]), context
    )
    assert recording_proposal.review is not None
    recording_review = await _approve(repository, recording_proposal.review)
    recording = await recording_tool.execute(
        RecordingPlanInput(
            paths=["uploads/synthetic_p300.set"],
            review_id=recording_review.review_id,
            proposal_hash=recording_review.proposal_hash,
        ),
        context,
    )
    assert recording.dataset_version is not None

    continuous_proposal = {
        "source_path": "artifacts/recording_merged.set",
        "analysis_highpass_hz": {"value": 0.1},
        "analysis_lowpass_hz": {"value": 30.0},
        "ica_highpass_hz": {"value": 1.0},
        "ica_lowpass_hz": {"value": 30.0},
        "reference": {"value": "average"},
        "auxiliary_channels": {"value": []},
        "asr_enabled": {"value": False},
        "execution_defaults": {"reference_channels": [], "asr_burst_criterion": 20.0},
    }
    continuous_review = await repository.create_review(
        ReviewRequest(
            review_id="review_real_continuous",
            run_id=run.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash=_canonical_hash(continuous_proposal),
            parent_version_id=recording.dataset_version.version_id,
            proposal=continuous_proposal,
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
    )
    continuous_review = await _approve(repository, continuous_review)
    continuous = await ApplyContinuousPreprocessingTool(runner).execute(
        ContinuousApplyInput(
            path="artifacts/recording_merged.set",
            parent_version_id=recording.dataset_version.version_id,
            review_id=continuous_review.review_id,
            proposal_hash=continuous_review.proposal_hash,
            reference_mode="average",
            reference_channels=[],
            auxiliary_channels=[],
        ),
        context,
    )
    assert continuous.dataset_version is not None

    fitted = await FitIcaTool(runner).execute(
        FitIcaInput(
            analysis_path="artifacts/continuous_analysis.set",
            ica_path="artifacts/continuous_ica.set",
            parent_version_id=continuous.dataset_version.version_id,
        ),
        context,
    )
    assert fitted.review is not None and fitted.dataset_version is not None
    ica_review = await _approve(repository, fitted.review)
    cleaned = await ApplyIcaDecisionTool(runner).execute(
        ApplyIcaInput(
            path="artifacts/ica_fitted.set",
            parent_version_id=fitted.dataset_version.version_id,
            review_id=ica_review.review_id,
            proposal_hash=ica_review.proposal_hash,
        ),
        context,
    )
    assert cleaned.dataset_version is not None

    epoch_proposal = await ProposeEpochsTool(runner).execute(
        EpochProposalInput(
            path="artifacts/ica_clean.set",
            parent_version_id=cleaned.dataset_version.version_id,
        ),
        context,
    )
    assert epoch_proposal.review is not None
    epoch_review = await _approve(repository, epoch_proposal.review)
    epoched = await ApplyEpochDecisionTool(runner).execute(
        ApplyEpochInput(
            path="artifacts/ica_clean.set",
            parent_version_id=cleaned.dataset_version.version_id,
            review_id=epoch_review.review_id,
            proposal_hash=epoch_review.proposal_hash,
        ),
        context,
    )
    assert epoched.dataset_version is not None

    erp = await AnalyzeErpWorkbenchTool().execute(
        ErpWorkbenchInput(path="artifacts/epochs_erp_clean.set"), context
    )
    tfr = await AnalyzeTfrTool(runner).execute(
        TfrInput(path="artifacts/epochs_tfr_clean.set"), context
    )
    assert erp.result["paradigm_id"] == "p300-oddball"
    assert tfr.result["summary"]
