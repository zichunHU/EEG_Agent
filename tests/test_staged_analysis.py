from __future__ import annotations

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
from conftest import create_run
from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.domain import (
    DatasetStage,
    DatasetVersion,
    ReviewDecisionInput,
    ReviewKind,
    ReviewRequest,
    RunGoal,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.models.controller import RuntimeModelStatus
from eeg_agent.models.openai_compatible import (
    ModelConnectionResult,
    OpenAICompatibleModelClient,
)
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
)
from eeg_agent.tools.workbench import _canonical_hash
from eeg_agent.workspace import WorkspaceManager


@pytest.fixture
async def staged_context(
    tmp_path: Path,
) -> tuple[Repository, WorkspaceManager, ToolContext]:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="staged analysis"), max_turns=40, auto_allow_tools=set()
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


class FakeWorkbenchRunner:
    async def workbench(
        self,
        action: str,
        config_path: Path,
        staging_dir: Path,
        *,
        timeout_seconds: float | None = None,
    ) -> Path:
        del config_path, timeout_seconds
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
                    "candidate_epochs": [2],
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
    assert [item.stage for item in await repository.list_dataset_versions(context.run_id)] == [
        DatasetStage.RECORDING,
        DatasetStage.CONTINUOUS,
        DatasetStage.ICA_FITTED,
        DatasetStage.ICA_CLEAN,
        DatasetStage.EPOCHED,
    ]
    assert len(await repository.list_visual_evidence(context.run_id)) == 3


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
            bootstrap_iterations=100,
            permutation_iterations=100,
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
    )

    tfr = await AnalyzeTfrTool(FakeWorkbenchRunner()).execute(  # type: ignore[arg-type]
        TfrInput(path="artifacts/epochs_tfr_clean.set"), context
    )
    assert tfr.result["summary"][0]["theta_db"] == 1.0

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
    visual_path = next(
        item.relative_path for item in erp.artifacts if item.artifact_type == "png"
    )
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
    manifest = json.loads(
        workspace.resolve_relative(context.run_id, bundle.result["manifest"]).read_text()
    )
    assert any(item["path"] == "artifacts/report.md" for item in manifest["files"])
    assert manifest["superseded_artifacts"] == ["artifacts/old.md"]
    bindings = json.loads(
        workspace.resolve_relative(context.run_id, bundle.result["bindings"]).read_text()
    )
    assert len(bindings["claims"]) >= 2
    qwen_claim = next(item for item in bindings["claims"] if item["claim_id"] == "qwen_claim_1")
    assert qwen_claim["structured_evidence"][0]["path"] == structured_path
    assert qwen_claim["visual_evidence"][0]["path"] == visual_path
    report = workspace.resolve_relative(context.run_id, bundle.result["report"]).read_text()
    assert "Qwen 多模态综合叙述" in report
    assert "artifacts/old.md" in report
    empty_csv = workspace.staging_path(context.run_id, "empty-csv")
    empty_csv.mkdir()
    analysis._write_csv(empty_csv / "empty.csv", [])
    fallback_bindings = analysis._report_bindings([], [])
    fallback_report = analysis._markdown_report(
        "Fallback",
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
        '{"claims": [{"text": "x", "structured_evidence_paths": {}, '
        '"visual_evidence_paths": []}]}',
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
        analysis._load_narrative_evidence(
            context, artifacts, "artifacts/report.md", None
        )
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
            ArtifactPublication(
                bad_structured, bad_structured.name, "json", "invalid result"
            ),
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


def test_erp_workbench_rejects_epochs_without_confirmed_correct_ui(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    epochs = _synthetic_epochs()["22"]
    monkeypatch.setattr(
        analysis.mne,
        "read_epochs_eeglab",
        lambda *_args, **_kwargs: epochs,
    )
    with pytest.raises(ValueError, match="confirmed correct UI"):
        analysis._analyze_erp(
            tmp_path / "epochs.set",
            ErpWorkbenchInput(
                path="artifacts/epochs.set",
                bootstrap_iterations=100,
                permutation_iterations=100,
            ),
            tmp_path,
        )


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
