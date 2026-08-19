from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import httpx
import mne  # type: ignore[import-untyped]
import numpy as np
import pytest
from fastapi.testclient import TestClient

import eeg_agent.tools.analysis as analysis
import eeg_agent.tools.staged as staged
from conftest import create_run
from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.domain import (
    Artifact,
    ArtifactReference,
    DatasetStage,
    DatasetVersion,
    EventType,
    ReviewDecisionInput,
    ReviewKind,
    ReviewRequest,
    RunConstraints,
    RunGoal,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.models.controller import RuntimeModelStatus
from eeg_agent.models.openai_compatible import (
    ModelConnectionResult,
    OpenAICompatibleModelClient,
)
from eeg_agent.paradigms import default_paradigm_registry
from eeg_agent.storage import Repository
from eeg_agent.tools.analysis import (
    AnalyzeBehaviorTool,
    AnalyzeErpWorkbenchTool,
    AnalyzeTfrTool,
    AssembleAnalysisBundleTool,
    AssembleBundleInput,
    BehaviorInput,
    ErpWorkbenchInput,
    TfrInput,
)
from eeg_agent.tools.base import ToolContext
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
    _normalize_component_numbers,
)
from eeg_agent.tools.workbench import _canonical_hash
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


@pytest.fixture
async def staged_context(
    tmp_path: Path,
) -> tuple[Repository, WorkspaceManager, ToolContext]:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="staged analysis",
            constraints=RunConstraints(paradigm_id="sub03-ui"),
        ),
        max_turns=40,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    return (
        repository,
        workspace,
        ToolContext(
            run_id=run.run_id,
            step_id="step_staged",
            repository=repository,
            workspace=workspace,
        ),
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, [1]),
        ([1, 2, 3], [1, 2, 3]),
        (None, []),
        ("1,2,3", [1, 2, 3]),
        ("IC1, IC2", [1, 2]),
    ],
)
def test_normalize_component_numbers(value: Any, expected: list[int]) -> None:
    assert _normalize_component_numbers(value) == expected


class FakeWorkbenchRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.scalar_candidate_epochs = False

    async def workbench(
        self,
        action: str,
        config_path: Path,
        staging_dir: Path,
        *,
        timeout_seconds: float | None = None,
        output_callback: object | None = None,
    ) -> Path:
        config_text = await asyncio.to_thread(config_path.read_text, encoding="utf-8")
        config = json.loads(config_text)
        self.calls.append((action, config))
        del timeout_seconds
        files: list[str] = []
        result: dict[str, Any] = {"action": action}
        if action == "recording_probe":
            result.update(
                {
                    "compatible": True,
                    "suggested_crop_end_samples": [100],
                    "recordings": [{"event_count": 20}],
                }
            )
        elif action == "recording_apply":
            files = ["recording_merged.set", "recording_merged.fdt"]
            result.update({"boundary_count": 1, "event_count": 20})
        elif action == "continuous_apply":
            files = [
                "continuous_analysis.set",
                "continuous_analysis.fdt",
                "continuous_ica.set",
                "continuous_ica.fdt",
                "continuous_analysis_psd.png",
            ]
            result.update({"numerical_rank": 3, "interpolated_channels": ["Fz"]})
        elif action == "ica_fit":
            if callable(output_callback):
                await output_callback(
                    "[ICA] input channels=64 points=646200 sampling_rate_hz=250 max_iterations=512"
                )
                await output_callback(
                    "step 50 - lrate 0.001000, wchange 0.00001000, angledelta 1.0 deg"
                )
                await output_callback(
                    "[ICA] completed status=completed elapsed_seconds=12.500 max_iterations=512"
                )
            files = ["ica_fitted.set", "ica_fitted.fdt", "ica_candidates.png"]
            result.update(
                {
                    "candidate_components": [1],
                    "probabilities": [[0.01, 0.9]],
                    "classes": ["Brain", "Eye"],
                }
            )
        elif action == "ica_apply":
            files = ["ica_clean.set", "ica_clean.fdt"]
            result["removed_components"] = [1]
        elif action == "epoch_propose":
            files = ["epoch_candidates.png"]
            result.update(
                {
                    "candidate_epochs": 2 if self.scalar_candidate_epochs else [2],
                    "max_abs_uv": [20.0, 180.0],
                    "joint_probability_z": [0.2, 6.0],
                    "abnormal_channel_fraction": [0.0, 0.5],
                }
            )
        elif action == "epoch_apply":
            files = [
                "epochs_erp_clean.set",
                "epochs_erp_clean.fdt",
                "epochs_tfr_clean.set",
                "epochs_tfr_clean.fdt",
            ]
            result.update({"removed_epochs": [2], "accepted_epoch_count": 1})
        elif action == "tfr_analyze":
            files = ["tfr_Fz_21.png", "tfr_Fz_21.mat"]
            result["summary"] = [
                {"channel": "Fz", "condition": "21", "theta_db": 1.0, "alpha_db": -0.5}
            ]
        else:
            raise AssertionError(action)
        for name in files:
            (staging_dir / name).write_bytes(b"fake-" + name.encode())
        manifest: dict[str, Any] | list[dict[str, Any]]
        rows = [{"name": name, "sha256": "0" * 64, "size_bytes": 1} for name in files]
        manifest = rows[0] if len(rows) == 1 else rows
        result["output_manifest"] = manifest
        result_path = staging_dir / "workbench_result.json"
        result_path.write_text(json.dumps(result), encoding="utf-8")
        return result_path


async def _approve(
    repository: Repository,
    review: ReviewRequest,
    selected: list[str] | None = None,
) -> ReviewRequest:
    return await repository.decide_review(
        review.review_id,
        ReviewDecisionInput(
            decision="approve",
            proposal_hash=review.proposal_hash,
            selected_candidate_ids=selected or [],
        ),
    )


@pytest.mark.asyncio
async def test_all_mutating_stages_require_reviews_and_create_version_chain(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    source = workspace.upload_path(context.run_id, "source.set")
    source.write_bytes(b"set")
    workspace.upload_path(context.run_id, "source.fdt").write_bytes(b"fdt")
    runner = FakeWorkbenchRunner()

    recording_tool = ApplyRecordingPlanTool(runner)  # type: ignore[arg-type]
    proposal = await recording_tool.execute(
        RecordingPlanInput(paths=["uploads/source.set"]), context
    )
    assert proposal.review is not None
    assert proposal.review.proposal["crop_end_samples"] == [100]
    approved_recording = await _approve(repository, proposal.review)
    recording = await recording_tool.execute(
        RecordingPlanInput(
            paths=["uploads/source.set"],
            review_id=approved_recording.review_id,
            proposal_hash=approved_recording.proposal_hash,
        ),
        context,
    )
    assert recording.dataset_version is not None
    assert recording.dataset_version.stage is DatasetStage.RECORDING
    assert set(recording.dataset_version.source_hashes) == {"source.set", "source.fdt"}

    continuous_proposal = {
        "analysis_highpass_hz": {"value": 0.1},
        "analysis_lowpass_hz": {"value": 30.0},
        "ica_highpass_hz": {"value": 1.0},
        "ica_lowpass_hz": {"value": 30.0},
        "reference": {"value": "channels"},
        "asr_enabled": {"value": False},
    }
    continuous_review = await repository.create_review(
        ReviewRequest(
            review_id="review_continuous",
            run_id=context.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash=_canonical_hash(continuous_proposal),
            parent_version_id=recording.dataset_version.version_id,
            proposal=continuous_proposal,
            candidate_ids=["Fz"],
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
    )

    approved_continuous = await _approve(repository, continuous_review, ["Fz"])
    assert approved_continuous.execution_config_hash != continuous_review.execution_config_hash
    with pytest.raises(WorkspaceError, match="differs from the approved proposal"):
        await ApplyContinuousPreprocessingTool(runner).execute(  # type: ignore[arg-type]
            ContinuousApplyInput(
                path="artifacts/recording_merged.set",
                parent_version_id=recording.dataset_version.version_id,
                review_id=approved_continuous.review_id,
                proposal_hash=approved_continuous.proposal_hash,
                analysis_lowpass_hz=29.0,
                bad_channels=["Fz"],
            ),
            context,
        )
    continuous = await ApplyContinuousPreprocessingTool(runner).execute(  # type: ignore[arg-type]
        ContinuousApplyInput(
            path="artifacts/recording_merged.set",
            parent_version_id=recording.dataset_version.version_id,
            review_id=approved_continuous.review_id,
            proposal_hash=approved_continuous.proposal_hash,
            bad_channels=["Fz"],
        ),
        context,
    )
    assert continuous.dataset_version is not None

    fitted = await FitIcaTool(runner).execute(  # type: ignore[arg-type]
        FitIcaInput(
            analysis_path="artifacts/continuous_analysis.set",
            ica_path="artifacts/continuous_ica.set",
            parent_version_id=continuous.dataset_version.version_id,
        ),
        context,
    )
    assert fitted.review is not None
    approved_ica = await _approve(repository, fitted.review, ["IC1"])
    cleaned = await ApplyIcaDecisionTool(runner).execute(  # type: ignore[arg-type]
        ApplyIcaInput(
            path="artifacts/ica_fitted.set",
            parent_version_id=fitted.dataset_version.version_id,  # type: ignore[union-attr]
            review_id=approved_ica.review_id,
            proposal_hash=approved_ica.proposal_hash,
        ),
        context,
    )
    assert cleaned.dataset_version is not None

    epoch_proposal = await ProposeEpochsTool(runner).execute(  # type: ignore[arg-type]
        EpochProposalInput(
            path="artifacts/ica_clean.set",
            parent_version_id=cleaned.dataset_version.version_id,
        ),
        context,
    )
    assert epoch_proposal.review is not None
    proposal_config = next(config for action, config in runner.calls if action == "epoch_propose")
    assert proposal_config["attach_response_metadata"] is True
    assert proposal_config["correct_response_events"] == ["201"]
    assert proposal_config["incorrect_response_events"] == ["202"]
    assert proposal_config["trial_boundary_events"] == ["boundary", "11"]
    approved_epoch = await _approve(repository, epoch_proposal.review, ["epoch:2"])
    epoched = await ApplyEpochDecisionTool(runner).execute(  # type: ignore[arg-type]
        ApplyEpochInput(
            path="artifacts/ica_clean.set",
            parent_version_id=cleaned.dataset_version.version_id,
            review_id=approved_epoch.review_id,
            proposal_hash=approved_epoch.proposal_hash,
        ),
        context,
    )
    assert epoched.dataset_version is not None
    apply_config = next(config for action, config in runner.calls if action == "epoch_apply")
    assert apply_config["correct_response_events"] == ["201"]
    assert apply_config["incorrect_response_events"] == ["202"]
    assert [item.stage for item in await repository.list_dataset_versions(context.run_id)] == [
        DatasetStage.RECORDING,
        DatasetStage.CONTINUOUS,
        DatasetStage.ICA_FITTED,
        DatasetStage.ICA_CLEAN,
        DatasetStage.EPOCHED,
    ]
    assert len(await repository.list_visual_evidence(context.run_id)) == 3


@pytest.mark.asyncio
async def test_reviewed_event_mapping_flows_into_epoch_and_tfr_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="P300 analysis with confirmed imported event aliases",
            constraints=RunConstraints(paradigm_id="p300-oddball"),
        ),
        max_turns=30,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(run.run_id, "step_mapping", repository, workspace)
    proposal = {
        "event_mapping": {"square": "target", "rt": "response"},
        "analysis_highpass_hz": {"value": 0.1},
    }
    review = await repository.create_review(
        ReviewRequest(
            review_id="review_confirmed_mapping",
            run_id=run.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash=_canonical_hash(proposal),
            proposal=proposal,
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
    )
    await _approve(repository, review)

    payload = b"ica-clean"
    clean_path = workspace.artifact_path(run.run_id, "ica_clean.set")
    clean_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    reference = ArtifactReference(
        relative_path="artifacts/ica_clean.set",
        sha256=digest,
        artifact_type="set",
    )
    await repository.add_artifacts(
        [
            Artifact(
                artifact_id="artifact_confirmed_mapping",
                run_id=run.run_id,
                artifact_type="set",
                relative_path=reference.relative_path,
                created_by_step=context.step_id,
                description="ICA-clean test artifact",
                size_bytes=len(payload),
                sha256=digest,
                created_at=utc_now(),
            )
        ]
    )
    version = await repository.add_dataset_version(
        DatasetVersion(
            version_id="version_confirmed_mapping",
            run_id=run.run_id,
            stage=DatasetStage.ICA_CLEAN,
            profile_name="test",
            config_hash="a" * 64,
            source_hashes={"source.set": "b" * 64},
            artifacts=[reference],
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
    )
    runner = FakeWorkbenchRunner()
    runner.scalar_candidate_epochs = True
    epoch = await ProposeEpochsTool(runner).execute(  # type: ignore[arg-type]
        EpochProposalInput(
            path="artifacts/ica_clean.set",
            parent_version_id=version.version_id,
            event_types=["square"],
        ),
        context,
    )

    assert epoch.review is not None
    assert epoch.review.candidate_ids == ["epoch:2"]
    assert epoch.review.proposal["event_types"] == ["square"]
    assert epoch.review.proposal["attach_response_metadata"] is False
    base_hash = default_paradigm_registry().get("p300-oddball").config_hash
    assert epoch.review.proposal["paradigm_hash"] != base_hash

    channels = ["Fz", "Cz", "Pz"]
    erp_sfreq = 128.0
    erp_samples = 129
    erp_epochs = mne.EpochsArray(
        np.zeros((6, len(channels), erp_samples)),
        mne.create_info(channels, erp_sfreq, ch_types="eeg"),
        events=np.column_stack([np.arange(6) * 200, np.zeros(6, dtype=int), np.ones(6, dtype=int)]),
        event_id={"square": 1},
        tmin=-0.2,
        verbose="ERROR",
    )
    erp_epochs.set_montage("standard_1020")
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: erp_epochs,
    )
    erp = await AnalyzeErpWorkbenchTool().execute(
        ErpWorkbenchInput(path="artifacts/epochs_erp_clean.set"),
        context,
    )
    assert erp.result["conditions"] == {"target": 6}
    assert erp.result["reference_condition"] is None
    assert erp.result["comparison_available"] is False
    assert erp.result["analysis_mode"] == "single_condition_descriptive"
    assert erp.result["components"][0]["condition"] == "target"
    assert erp.result["components"][0]["mean_difference_uv"] is None
    assert {item.artifact_type for item in erp.artifacts} >= {"json", "csv", "png"}

    tfr_path = workspace.artifact_path(run.run_id, "epochs_tfr_clean.set")
    tfr_path.write_bytes(b"epochs")
    tfr_sfreq = 128.0
    tfr_samples = 256
    tfr_epochs = mne.EpochsArray(
        np.zeros((3, len(channels), tfr_samples)),
        mne.create_info(channels, tfr_sfreq, ch_types="eeg"),
        events=np.column_stack([np.arange(3) * 300, np.zeros(3, dtype=int), np.ones(3, dtype=int)]),
        event_id={"square": 1},
        tmin=-0.8,
        verbose="ERROR",
    )
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: tfr_epochs,
    )
    await AnalyzeTfrTool(runner).execute(  # type: ignore[arg-type]
        TfrInput(path="artifacts/epochs_tfr_clean.set"),
        context,
    )
    tfr_config = runner.calls[-1][1]
    assert "square" in tfr_config["event_types"]
    assert tfr_config["condition_labels"]["square"]
    assert tfr_config["requested_time_window_ms"] == [-800.0, 1200.0]
    assert tfr_config["time_window_ms"] == pytest.approx(
        [float(tfr_epochs.times[0] * 1_000), float(tfr_epochs.times[-1] * 1_000)]
    )


async def _register_continuous_parent(
    repository: Repository,
    workspace: WorkspaceManager,
    context: ToolContext,
    *,
    stage: DatasetStage = DatasetStage.CONTINUOUS,
    run_id: str | None = None,
) -> DatasetVersion:
    target_run = run_id or context.run_id
    workspace.ensure_run(target_run)
    references: list[ArtifactReference] = []
    artifacts: list[Artifact] = []
    for name in ("continuous_analysis.set", "continuous_ica.set"):
        path = workspace.artifact_path(target_run, name)
        payload = f"content:{name}".encode()
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        relative = f"artifacts/{name}"
        references.append(
            ArtifactReference(relative_path=relative, sha256=digest, artifact_type="set")
        )
        artifacts.append(
            Artifact(
                artifact_id=f"artifact_{target_run}_{name}",
                run_id=target_run,
                artifact_type="set",
                relative_path=relative,
                created_by_step=context.step_id,
                description="continuous test artifact",
                size_bytes=len(payload),
                sha256=digest,
                created_at=utc_now(),
            )
        )
    await repository.add_artifacts(artifacts)
    version = DatasetVersion(
        version_id=f"version_{target_run}_{stage}",
        run_id=target_run,
        stage=stage,
        profile_name="test-parent",
        config_hash="a" * 64,
        source_hashes={"source.set": "b" * 64},
        artifacts=references,
        created_by_step=context.step_id,
        created_at=utc_now(),
    )
    return await repository.add_dataset_version(version)


@pytest.mark.asyncio
async def test_fit_ica_rejects_cross_run_parent(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    foreign = await repository.create_run(
        RunGoal(goal="foreign", constraints=RunConstraints(paradigm_id="p300-oddball")),
        max_turns=5,
        auto_allow_tools=set(),
    )
    parent = await _register_continuous_parent(
        repository, workspace, context, run_id=foreign.run_id
    )
    with pytest.raises(WorkspaceError, match="required Run and stage"):
        await FitIcaTool(FakeWorkbenchRunner()).execute(  # type: ignore[arg-type]
            FitIcaInput(
                analysis_path="artifacts/continuous_analysis.set",
                ica_path="artifacts/continuous_ica.set",
                parent_version_id=parent.version_id,
            ),
            context,
        )


@pytest.mark.asyncio
async def test_fit_ica_rejects_wrong_parent_stage(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    parent = await _register_continuous_parent(
        repository, workspace, context, stage=DatasetStage.RECORDING
    )
    with pytest.raises(WorkspaceError, match="required Run and stage"):
        await FitIcaTool(FakeWorkbenchRunner()).execute(  # type: ignore[arg-type]
            FitIcaInput(
                analysis_path="artifacts/continuous_analysis.set",
                ica_path="artifacts/continuous_ica.set",
                parent_version_id=parent.version_id,
            ),
            context,
        )


@pytest.mark.asyncio
async def test_fit_ica_rejects_artifact_not_owned_by_parent(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    parent = await _register_continuous_parent(repository, workspace, context)
    with pytest.raises(WorkspaceError, match="not an artifact"):
        await FitIcaTool(FakeWorkbenchRunner()).execute(  # type: ignore[arg-type]
            FitIcaInput(
                analysis_path="artifacts/not-owned-continuous_analysis.set",
                ica_path="artifacts/continuous_ica.set",
                parent_version_id=parent.version_id,
            ),
            context,
        )


@pytest.mark.asyncio
async def test_fit_ica_rejects_changed_artifact_hash(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    parent = await _register_continuous_parent(repository, workspace, context)
    workspace.artifact_path(context.run_id, "continuous_analysis.set").write_bytes(b"changed")
    with pytest.raises(WorkspaceError, match="content hash"):
        await FitIcaTool(FakeWorkbenchRunner()).execute(  # type: ignore[arg-type]
            FitIcaInput(
                analysis_path="artifacts/continuous_analysis.set",
                ica_path="artifacts/continuous_ica.set",
                parent_version_id=parent.version_id,
            ),
            context,
        )


@pytest.mark.asyncio
async def test_fit_ica_passes_dedicated_copy_configuration(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    parent = await _register_continuous_parent(repository, workspace, context)
    runner = FakeWorkbenchRunner()

    output = await FitIcaTool(runner, resample_rate_hz=250).execute(  # type: ignore[arg-type]
        FitIcaInput(
            analysis_path="artifacts/continuous_analysis.set",
            ica_path="artifacts/continuous_ica.set",
            parent_version_id=parent.version_id,
        ),
        context,
    )

    assert runner.calls[-1][0] == "ica_fit"
    config = runner.calls[-1][1]
    assert config["resample_rate_hz"] == 250
    assert config["excluded_channels"] == ["HEO", "VEO", "EKG", "EMG", "Trigger"]
    assert output.dataset_version is not None
    assert output.dataset_version.stage == DatasetStage.ICA_FITTED
    assert output.dataset_version.parent_version_id == parent.version_id
    progress_events = [
        event
        for event in await repository.list_events(context.run_id)
        if event.event_type is EventType.FIT_ICA_PROGRESS
    ]
    assert progress_events
    assert progress_events[-1].payload["status"] == "converged"
    assert progress_events[-1].payload["iteration"] == 50
    assert progress_events[-1].payload["max_iterations"] == 512
    assert progress_events[-1].payload["channel_count"] == 64
    assert progress_events[-1].payload["point_count"] == 646200
    assert progress_events[-1].payload["sampling_rate_hz"] == 250


@pytest.mark.asyncio
async def test_ica_progress_reports_start_nonconvergence_and_iteration_limit(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, _, context = staged_context
    reporter = staged._IcaProgressReporter(context)

    assert reporter.completion_status == "completed"
    await reporter.handle_output("[ICA] started_at=2026-08-02T15:00:00.000")
    await reporter.handle_output("runica(): QUITTING - weight matrix may not be invertible!")
    reporter.iteration = 512
    assert reporter.completion_status == "max_iterations_reached"

    statuses = [
        event.payload["status"]
        for event in await repository.list_events(context.run_id)
        if event.event_type is EventType.FIT_ICA_PROGRESS
    ]
    assert statuses == ["starting", "not_converged"]


def _synthetic_epochs() -> mne.EpochsArray:
    channels = [
        "Fp1",
        "Fz",
        "F3",
        "F7",
        "FC1",
        "FC2",
        "C3",
        "Cz",
        "C4",
        "CP1",
        "CP2",
        "P3",
        "Pz",
        "P4",
        "P7",
        "P8",
        "O1",
        "Oz",
        "O2",
    ]
    sfreq = 250.0
    samples = 301
    rng = np.random.default_rng(7)
    data = rng.normal(0, 1e-6, (20, len(channels), samples))
    codes = np.repeat(np.arange(21, 26), 4)
    for trial, code in enumerate(codes):
        data[trial, :, 140:180] += (code - 21) * 0.25e-6
    info = mne.create_info(channels, sfreq, ch_types="eeg")
    epochs = mne.EpochsArray(
        data,
        info,
        events=np.column_stack([np.arange(20) * 400, np.zeros(20, int), codes]),
        event_id={str(code): code for code in range(21, 26)},
        tmin=-0.2,
        verbose="ERROR",
    )
    epochs.set_montage("standard_1020")
    return epochs


@pytest.mark.asyncio
async def test_behavior_erp_tfr_and_final_bundle(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, workspace, context = staged_context
    continuous_path = workspace.artifact_path(context.run_id, "ica_clean.set")
    continuous_path.write_bytes(b"set")
    epochs_path = workspace.artifact_path(context.run_id, "epochs_erp_clean.set")
    epochs_path.write_bytes(b"set")
    tfr_path = workspace.artifact_path(context.run_id, "epochs_tfr_clean.set")
    tfr_path.write_bytes(b"set")

    raw = mne.io.RawArray(
        np.zeros((1, 1_000)),
        mne.create_info(["Fz"], 100, ch_types="eeg"),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations(
            onset=[1.0, 1.4, 3.0, 3.3, 5.0, 5.1],
            duration=[0] * 6,
            description=["S 21", "S201", "S 22", "S202", "S 23", "boundary"],
        )
    )
    monkeypatch.setattr(analysis, "_read_raw", lambda _source: raw.copy())
    behavior = await AnalyzeBehaviorTool().execute(
        BehaviorInput(path="artifacts/ica_clean.set", bootstrap_iterations=100),
        context,
    )
    assert behavior.result["total_trials"] == 3
    assert behavior.result["conditions"]["correct_ui"]["accuracy"] == 1.0

    epochs = _synthetic_epochs()
    monkeypatch.setattr(analysis.mne, "read_epochs_eeglab", lambda *_args, **_kwargs: epochs)
    real_topographies = analysis._plot_topographies
    monkeypatch.setattr(analysis, "_plot_topographies", lambda *_args: None)
    erp = await AnalyzeErpWorkbenchTool().execute(
        ErpWorkbenchInput(
            path="artifacts/epochs_erp_clean.set",
        ),
        context,
    )
    assert erp.result["conditions"] == {
        "correct_ui": 4,
        "semantic_error": 4,
        "attribute_error": 4,
        "structure_error": 4,
        "missing_information": 4,
        "all_errors": 16,
    }
    assert all("permutation_p_holm" in row for row in erp.result["components"])
    assert analysis._holm([]) == []
    assert analysis._holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    topology_dir = workspace.staging_path(context.run_id, "real-topography")
    topology_dir.mkdir()
    real_topographies(
        {name: epochs[[key]] for key, name in analysis.CONDITIONS.items()},
        topology_dir / "topography.png",
        "correct_ui",
        [0.3],
    )

    tfr_runner = FakeWorkbenchRunner()
    tfr = await AnalyzeTfrTool(tfr_runner).execute(  # type: ignore[arg-type]
        TfrInput(path="artifacts/epochs_tfr_clean.set"), context
    )
    assert tfr.result["summary"][0]["theta_db"] == 1.0
    tfr_config = tfr_runner.calls[-1][1]
    paradigm_tfr = default_paradigm_registry().get("sub03-ui").tfr
    assert tfr_config["cycles"] == list(paradigm_tfr.cycles)
    assert tfr_config["summary_window_ms"] == [0.0, 800.0]
    assert tfr_config["channels"] == paradigm_tfr.channels

    version = DatasetVersion(
        version_id="version_final",
        run_id=context.run_id,
        stage=DatasetStage.EPOCHED,
        parent_version_id=None,
        profile_name="test",
        config_hash="1" * 64,
        source_hashes={"source.set": "2" * 64},
        created_by_step=context.step_id,
        created_at=utc_now(),
    )
    await repository.add_dataset_version(version)
    narrative_staging = workspace.staging_path(context.run_id, "narrative")
    narrative_staging.mkdir()
    narrative_report = narrative_staging / "qwen.md"
    narrative_report.write_text("# Qwen\n\nEvidence-bound narrative.", encoding="utf-8")
    structured_path = behavior.artifacts[0].relative_path
    visual_path = next(item.relative_path for item in erp.artifacts if item.artifact_type == "png")
    narrative_result = narrative_staging / "qwen.json"
    narrative_result.write_text(
        json.dumps(
            {
                "claims": [
                    {
                        "text": "Qwen grounded claim",
                        "structured_evidence_paths": [structured_path],
                        "visual_evidence_paths": [visual_path],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    superseded = narrative_staging / "old.md"
    superseded.write_text("old", encoding="utf-8")
    await ArtifactPublisher(repository, workspace).publish(
        run_id=context.run_id,
        step_id=context.step_id,
        entries=[
            ArtifactPublication(narrative_report, "qwen.md", "md", "qwen narrative"),
            ArtifactPublication(narrative_result, "qwen.json", "json", "qwen claims"),
            ArtifactPublication(superseded, "old.md", "md", "old narrative"),
        ],
    )
    bundle = await AssembleAnalysisBundleTool().execute(
        AssembleBundleInput(
            dataset_version_id=version.version_id,
            narrative_report_path="artifacts/qwen.md",
            narrative_result_path="artifacts/qwen.json",
            superseded_artifact_paths=["artifacts/old.md"],
        ),
        context,
    )
    assert bundle.result["manifest"] == "artifacts/manifest.json"
    provenance = json.loads(
        workspace.resolve_relative(context.run_id, bundle.result["provenance"]).read_text(
            encoding="utf-8"
        )
    )
    assert set(provenance) >= {
        "git_commit",
        "environment",
        "python_packages",
        "matlab_version",
        "eeglab_version",
        "paradigm_version",
        "analysis_protocol",
        "model_profile_revision",
        "prompt_hash",
        "skill_hash",
    }
    assert provenance["paradigm_version"]["paradigm_id"] == "sub03-ui"
    manifest = json.loads(
        workspace.resolve_relative(context.run_id, bundle.result["manifest"]).read_text()
    )
    assert any(item["path"] == "artifacts/report.md" for item in manifest["files"])
    assert manifest["superseded_artifacts"] == ["artifacts/old.md"]
    bindings = json.loads(
        workspace.resolve_relative(context.run_id, bundle.result["bindings"]).read_text(
            encoding="utf-8"
        )
    )
    assert len(bindings["claims"]) >= 2
    narrative_claim = next(
        item for item in bindings["claims"] if item["claim_id"] == "narrative_claim_1"
    )
    assert narrative_claim["structured_evidence"][0]["path"] == structured_path
    assert narrative_claim["visual_evidence"][0]["path"] == visual_path
    report = workspace.resolve_relative(context.run_id, bundle.result["report"]).read_text(
        encoding="utf-8"
    )
    assert "模型辅助综合叙述" in report
    assert "artifacts/old.md" in report
    empty_csv = workspace.staging_path(context.run_id, "empty-csv")
    empty_csv.mkdir()
    analysis._write_csv(empty_csv / "empty.csv", [])
    fallback_bindings = analysis._report_bindings([], [])
    fallback_report = analysis._markdown_report(
        "Fallback",
        default_paradigm_registry().get("sub03-ui"),
        version.version_id,
        [],
        [],
        [],
        fallback_bindings,
    )
    assert "尚无可安全提取" in fallback_report
    assert fallback_bindings["claims"][0]["claim_id"] == "processing_provenance"


@pytest.mark.asyncio
async def test_narrative_bundle_validation_rejects_unbound_or_cross_run_evidence(
    staged_context: tuple[Repository, WorkspaceManager, ToolContext],
) -> None:
    repository, workspace, context = staged_context
    source_dir = workspace.staging_path(context.run_id, "narrative-errors")
    source_dir.mkdir()
    report = source_dir / "report.md"
    report.write_text("# Narrative", encoding="utf-8")
    evidence = source_dir / "evidence.json"
    evidence.write_text("{}", encoding="utf-8")
    malformed = source_dir / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    claims_object = source_dir / "claims-object.json"
    claims_object.write_text('{"claims": {}}', encoding="utf-8")
    bad_claim = source_dir / "bad-claim.json"
    bad_claim.write_text('{"claims": [{}]}', encoding="utf-8")
    bad_lists = source_dir / "bad-lists.json"
    bad_lists.write_text(
        '{"claims": [{"text": "x", "structured_evidence_paths": {}, "visual_evidence_paths": []}]}',
        encoding="utf-8",
    )
    missing_path = source_dir / "missing-path.json"
    missing_path.write_text(
        '{"claims": [{"text": "x", "structured_evidence_paths": '
        '["artifacts/missing.json"], "visual_evidence_paths": []}]}',
        encoding="utf-8",
    )
    artifacts = await ArtifactPublisher(repository, workspace).publish(
        run_id=context.run_id,
        step_id=context.step_id,
        entries=[
            ArtifactPublication(report, report.name, "md", "report"),
            ArtifactPublication(evidence, evidence.name, "json", "evidence"),
            ArtifactPublication(malformed, malformed.name, "json", "malformed"),
            ArtifactPublication(claims_object, claims_object.name, "json", "claims object"),
            ArtifactPublication(bad_claim, bad_claim.name, "json", "bad claim"),
            ArtifactPublication(bad_lists, bad_lists.name, "json", "bad lists"),
            ArtifactPublication(missing_path, missing_path.name, "json", "missing path"),
        ],
    )
    assert analysis._load_narrative_evidence(context, artifacts, None, None) == (None, [])
    with pytest.raises(ValueError, match="supplied together"):
        analysis._load_narrative_evidence(context, artifacts, "artifacts/report.md", None)
    with pytest.raises(ValueError, match="Markdown artifact"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/evidence.json",
            "artifacts/evidence.json",
        )
    with pytest.raises(ValueError, match="JSON artifact"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/report.md",
        )
    with pytest.raises(ValueError, match="valid claim bindings"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/malformed.json",
        )
    with pytest.raises(ValueError, match="must be a list"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/claims-object.json",
        )
    with pytest.raises(ValueError, match="malformed"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/bad-claim.json",
        )
    with pytest.raises(ValueError, match="paths must be lists"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/bad-lists.json",
        )
    with pytest.raises(ValueError, match="missing or cross-run"):
        analysis._load_narrative_evidence(
            context,
            artifacts,
            "artifacts/report.md",
            "artifacts/missing-path.json",
        )
    bad_structured = source_dir / "unknown_result.json"
    bad_structured.write_text("{", encoding="utf-8")
    irrelevant = source_dir / "other_result.json"
    irrelevant.write_text('{"ok": true}', encoding="utf-8")
    added = await ArtifactPublisher(repository, workspace).publish(
        run_id=context.run_id,
        step_id=context.step_id,
        entries=[
            ArtifactPublication(bad_structured, bad_structured.name, "json", "invalid result"),
            ArtifactPublication(irrelevant, irrelevant.name, "json", "irrelevant result"),
        ],
    )
    assert analysis._structured_claims(context, added) == []
    assert analysis._normalize_event(" Stimulus/S 21 ") == "21"

    own_version = DatasetVersion(
        version_id="version_own",
        run_id=context.run_id,
        stage=DatasetStage.EPOCHED,
        profile_name="own",
        config_hash="a" * 64,
        source_hashes={},
        created_by_step=context.step_id,
        created_at=utc_now(),
    )
    await repository.add_dataset_version(own_version)
    with pytest.raises(ValueError, match="Superseded artifacts"):
        await AssembleAnalysisBundleTool().execute(
            AssembleBundleInput(
                dataset_version_id=own_version.version_id,
                superseded_artifact_paths=["artifacts/not-present.md"],
            ),
            context,
        )
    foreign_run = await repository.create_run(
        RunGoal(goal="foreign"), max_turns=5, auto_allow_tools=set()
    )
    foreign_version = own_version.model_copy(
        update={"version_id": "version_foreign", "run_id": foreign_run.run_id}
    )
    await repository.add_dataset_version(foreign_version)
    with pytest.raises(ValueError, match="does not belong"):
        await AssembleAnalysisBundleTool().execute(
            AssembleBundleInput(dataset_version_id=foreign_version.version_id),
            context,
        )


@pytest.mark.asyncio
async def test_real_image_connection_probe_sends_png_and_requires_correct_colors() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.update(payload)
        content = payload["messages"][0]["content"]
        assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(
            200,
            json={
                "model": "qwen3.6-plus",
                "choices": [
                    {
                        "message": {
                            "content": ('{"background_color":"red","center_square_color":"blue"}')
                        }
                    }
                ],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModelClient(
        base_url="https://models.test/v1",
        api_key=None,
        model="qwen3.6-plus",
        client=client,
    )
    result = await model.test_connection(require_vision=True)
    await model.close()
    await client.aclose()
    assert result.vision_verified is True
    assert result.tested_modalities == ("text", "image")
    assert seen["response_format"] == {"type": "json_object"}


def test_behavior_reader_routes_supported_formats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        analysis.mne.io,
        "read_raw_brainvision",
        lambda *_args, **_kwargs: "brainvision",
    )
    monkeypatch.setattr(
        analysis.mne.io,
        "read_raw_eeglab",
        lambda *_args, **_kwargs: "eeglab",
    )
    assert analysis._read_raw(tmp_path / "sample.vhdr") == "brainvision"
    assert analysis._read_raw(tmp_path / "sample.set") == "eeglab"
    with pytest.raises(ValueError, match="continuous VHDR or SET"):
        analysis._read_raw(tmp_path / "sample.edf")


def test_erp_workbench_uses_descriptive_mode_without_reference_condition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    epochs = _synthetic_epochs()["22"]
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: epochs,
    )
    result, rows = analysis._analyze_erp(
        tmp_path / "epochs.set",
        tmp_path,
    )
    assert result["reference_condition"] is None
    assert result["configured_reference_condition"] == "correct_ui"
    assert result["comparison_available"] is False
    assert result["analysis_mode"] == "single_condition_descriptive"
    assert result["conditions"] == {"semantic_error": 4, "all_errors": 4}
    assert rows
    assert all(row["mean_difference_uv"] is None for row in rows)
    assert all(row["permutation_p_exploratory"] is None for row in rows)


def test_erp_rejects_epochs_without_any_configured_condition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    epochs = mne.EpochsArray(
        np.zeros((2, 3, 101)),
        mne.create_info(["Fz", "Cz", "Pz"], 100.0, ch_types="eeg"),
        events=np.array([[0, 0, 1], [200, 0, 1]]),
        event_id={"unknown": 1},
        tmin=-0.2,
        verbose="ERROR",
    )
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: epochs,
    )
    with pytest.raises(ValueError, match="any configured analysis condition"):
        analysis._analyze_erp(tmp_path / "epochs.set", tmp_path)


def test_effective_tfr_window_preserves_unreadable_or_mismatched_epochs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    requested = [-800.0, 1200.0]
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("unreadable")),
    )
    assert analysis._effective_tfr_window_ms(tmp_path / "missing.set", requested) == requested

    epochs = mne.EpochsArray(
        np.zeros((1, 1, 101)),
        mne.create_info(["Cz"], 100.0, ch_types="eeg"),
        events=np.array([[0, 0, 1]]),
        event_id={"square": 1},
        tmin=-0.2,
        verbose="ERROR",
    )
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: epochs,
    )
    assert analysis._effective_tfr_window_ms(tmp_path / "short.set", requested) == requested


def test_erp_plot_channel_fallback_and_condition_skip(tmp_path: Path) -> None:
    def one_channel_epochs(channel: str) -> mne.EpochsArray:
        return mne.EpochsArray(
            np.zeros((1, 1, 21)),
            mne.create_info([channel], 100.0, ch_types="eeg"),
            events=np.array([[0, 0, 1]]),
            event_id={"event": 1},
            tmin=-0.1,
            verbose="ERROR",
        )

    fallback = one_channel_epochs("Cz")
    analysis._plot_erps(
        {"target": fallback},
        tmp_path / "fallback.png",
        ["Pz"],
    )
    assert (tmp_path / "fallback.png").is_file()

    analysis._plot_erps(
        {"target": one_channel_epochs("Pz"), "other": one_channel_epochs("Cz")},
        tmp_path / "skip.png",
        ["Pz"],
    )
    assert (tmp_path / "skip.png").is_file()


def test_profile_vision_verification_visual_consent_and_model_context(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_connection(
        _self: OpenAICompatibleModelClient,
        *,
        require_vision: bool = False,
    ) -> ModelConnectionResult:
        assert require_vision is True
        return ModelConnectionResult(
            model="qwen3.6-plus",
            latency_ms=12,
            token_parameter="max_tokens",
            tested_modalities=("text", "image"),
            vision_verified=True,
        )

    async def fake_models(_self: OpenAICompatibleModelClient) -> list[str]:
        return ["qwen3.6-plus", "text-only"]

    monkeypatch.setattr(OpenAICompatibleModelClient, "test_connection", fake_connection)
    monkeypatch.setattr(OpenAICompatibleModelClient, "list_models", fake_models)
    created = client.post(
        "/api/model-profiles",
        json={
            "name": "Qwen Vision",
            "base_url": "https://models.test/v1",
            "model": "qwen3.6-plus",
            "temperature": 0.2,
            "max_tokens": 8_000,
            "timeout_seconds": 60,
            "retries": 2,
            "input_modalities": ["text", "image"],
        },
    )
    profile_id = created.json()["profile_id"]
    activated = client.put(
        "/api/model-profiles/active",
        json={"profile_id": profile_id},
    )
    assert activated.json()["runtime"]["verified_input_modalities"] == []
    tested = client.post(f"/api/model-profiles/{profile_id}/test")
    assert tested.status_code == 200
    assert tested.json()["vision_verified"] is True
    assert tested.json()["tested_modalities"] == ["text", "image"]
    models = client.get(f"/api/model-profiles/{profile_id}/models")
    assert models.json()["models"] == ["qwen3.6-plus", "text-only"]
    catalog = client.get("/api/model-profiles").json()
    assert catalog["runtime"]["verified_input_modalities"] == ["image", "text"]
    capabilities = {item["name"]: item["status"] for item in client.get("/api/capabilities").json()}
    assert capabilities["vision_analysis"] == "available"

    run_id = create_run(client)["run"]["run_id"]
    container = cast(Any, client.app).state.container
    portal = client.portal
    assert portal is not None
    path = container.workspace.artifact_path(run_id, "vision.png")
    payload = b"run-local-png"
    path.write_bytes(payload)
    visual = VisualEvidenceRef(
        visual_id="visual_test",
        run_id=run_id,
        source_kind="artifact",
        source_id="artifact_test",
        relative_path="artifacts/vision.png",
        sha256=hashlib.sha256(payload).hexdigest(),
        media_type="image/png",
        description="QC",
        created_by_step=None,
        created_at=utc_now(),
    )
    portal.call(container.repository.add_visual_evidence, visual)
    selected = client.post(
        f"/api/runs/{run_id}/visual-evidence/select",
        json={"visual_ids": ["visual_test"]},
    )
    assert selected.json()[0]["selected"] is True
    consent = client.post(
        f"/api/runs/{run_id}/vision-consent",
        json={"profile_id": profile_id, "source_kinds": ["artifact"]},
    )
    assert consent.status_code == 200
    container.model._status = RuntimeModelStatus(
        provider="openai_compatible",
        model="qwen3.6-plus",
        base_url="https://models.test/v1",
        configured=True,
        has_api_key=False,
        profile_id=profile_id,
        profile_name="Qwen Vision",
        input_modalities=("image", "text"),
        verified_input_modalities=("image", "text"),
    )
    context = portal.call(container.engine._model_context, run_id)
    assert len(context.visual_inputs) == 1
    assert context.visual_inputs[0].data_url.startswith("data:image/png;base64,")
