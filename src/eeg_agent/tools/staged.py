"""Concrete, review-gated EEGLAB processing stages."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.datasets import EegDatasetBundle
from eeg_agent.domain import (
    ArtifactReference,
    DatasetStage,
    DatasetVersion,
    PermissionLevel,
    ReviewKind,
    ReviewRequest,
    ToolSpec,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput
from .matlab import MatlabRunner
from .workbench import _canonical_hash, require_approved_review


class PublishedStageOutput(BaseModel):
    status: Literal["proposal_created", "applied", "fitted"]
    review: ReviewRequest | None = None
    dataset_version: DatasetVersion | None = None
    result: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactReference] = Field(default_factory=list)


class RecordingPlanInput(ToolInput):
    paths: list[str] = Field(min_length=1, max_length=16)
    crop_end_samples: list[int] = Field(default_factory=list, max_length=16)
    review_id: str | None = None
    proposal_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_crop_count(self) -> RecordingPlanInput:
        if self.crop_end_samples and len(self.crop_end_samples) != len(self.paths):
            raise ValueError("crop_end_samples must be empty or match paths")
        if (self.review_id is None) != (self.proposal_hash is None):
            raise ValueError("review_id and proposal_hash must be supplied together")
        return self


class ApplyRecordingPlanTool:
    input_model = RecordingPlanInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="apply_recording_plan",
        description=(
            "Propose or apply reviewed cropping/merging of compatible recordings. "
            "Application creates an immutable SET/FDT DatasetVersion."
        ),
        input_schema=RecordingPlanInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=900,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = RecordingPlanInput.model_validate(tool_input)
        if request.review_id is not None:
            review = await require_approved_review(
                context,
                review_id=request.review_id,
                proposal_hash=request.proposal_hash or "",
                parent_version_id=None,
                kind=ReviewKind.RECORDING,
            )
            approved_paths = list(review.proposal.get("paths", []))
            approved_crops = [int(value) for value in review.proposal.get("crop_end_samples", [])]
            if request.paths != approved_paths:
                raise WorkspaceError("Applied recording paths differ from the approved proposal")
            if request.crop_end_samples and request.crop_end_samples != approved_crops:
                raise WorkspaceError("Applied crop points differ from the approved proposal")
            config = {
                "paths": [
                    str(context.workspace.resolve_relative(context.run_id, path))
                    for path in approved_paths
                ],
                "crop_end_samples": approved_crops,
            }
            return await _run_and_publish(
                context,
                self.runner,
                action="recording_apply",
                config=config,
                stage=DatasetStage.RECORDING,
                profile_name="recording-v1",
                parent_version_id=None,
                timeout_seconds=900,
            )

        evidence_artifacts: list[ArtifactReference] = []
        probe_result: dict[str, Any] = {}
        crop_end_samples = request.crop_end_samples
        if not crop_end_samples:
            absolute_paths = [
                str(context.workspace.resolve_relative(context.run_id, path))
                for path in request.paths
            ]
            evidence_artifacts, probe_result = await _run_action_publish_evidence(
                context,
                self.runner,
                "recording_probe",
                {"paths": absolute_paths},
                timeout_seconds=900,
            )
            crop_end_samples = [
                int(value) for value in probe_result.get("suggested_crop_end_samples", [])
            ]
        proposal = {
            "paths": request.paths,
            "crop_end_samples": crop_end_samples,
            "operation": "crop_merge",
            "event_integrity_evidence": probe_result,
        }
        digest = _canonical_hash(proposal)
        review = await _create_review(
            context,
            ReviewKind.RECORDING,
            proposal,
            candidate_ids=[f"recording:{index + 1}" for index in range(len(request.paths))],
        )
        if digest != review.proposal_hash:
            raise WorkspaceError("Recording proposal hash calculation was inconsistent")
        return PublishedStageOutput(
            status="proposal_created",
            review=review,
            result=probe_result,
            artifacts=evidence_artifacts,
        )


class ContinuousApplyInput(ToolInput):
    path: str
    parent_version_id: str
    review_id: str
    proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    analysis_highpass_hz: float = Field(default=0.1, ge=0.01, lt=20)
    analysis_lowpass_hz: float = Field(default=30, gt=1, le=100)
    ica_highpass_hz: float = Field(default=1, ge=0.5, lt=20)
    ica_lowpass_hz: float = Field(default=30, gt=1, le=100)
    reference_mode: Literal["average", "channels", "keep_existing"] = "channels"
    reference_channels: list[str] = Field(default_factory=lambda: ["TP9", "TP10"])
    auxiliary_channels: list[str] = Field(default_factory=lambda: ["x_dir", "y_dir", "z_dir"])
    bad_channels: list[str] = Field(default_factory=list)
    asr_enabled: bool = False
    asr_burst_criterion: float = Field(default=20, ge=5, le=100)


class ApplyContinuousPreprocessingTool:
    input_model = ContinuousApplyInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="apply_continuous_preprocessing",
        description=(
            "Apply an approved continuous preprocessing proposal to create separate "
            "analysis-band and ICA-band immutable datasets."
        ),
        input_schema=ContinuousApplyInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        always_confirm=True,
        timeout_seconds=1200,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = ContinuousApplyInput.model_validate(tool_input)
        review = await require_approved_review(
            context,
            review_id=request.review_id,
            proposal_hash=request.proposal_hash,
            parent_version_id=request.parent_version_id,
            kind=ReviewKind.CONTINUOUS,
        )
        config = request.model_dump(exclude={"review_id", "proposal_hash", "parent_version_id"})
        config["path"] = str(context.workspace.resolve_relative(context.run_id, request.path))
        _ensure_review_values(review, config)
        return await _run_and_publish(
            context,
            self.runner,
            action="continuous_apply",
            config=config,
            stage=DatasetStage.CONTINUOUS,
            profile_name="continuous-preprocessing-v1",
            parent_version_id=request.parent_version_id,
            timeout_seconds=1200,
        )


class FitIcaInput(ToolInput):
    analysis_path: str
    ica_path: str
    parent_version_id: str
    random_seed: int = Field(default=20260604, ge=0, le=2**31 - 1)
    rank: int = Field(default=0, ge=0, le=512)
    probability_threshold: float = Field(default=0.8, ge=0.5, le=1)


class FitIcaTool:
    input_model = FitIcaInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="fit_ica",
        description=(
            "Fit deterministic rank-aware extended Infomax on the ICA branch, transfer "
            "weights to analysis data, run ICLabel, and create a component review."
        ),
        input_schema=FitIcaInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=7200,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = FitIcaInput.model_validate(tool_input)
        config = request.model_dump(exclude={"parent_version_id"})
        for field in ("analysis_path", "ica_path"):
            config[field] = str(context.workspace.resolve_relative(context.run_id, config[field]))
        output = await _run_and_publish(
            context,
            self.runner,
            action="ica_fit",
            config=config,
            stage=DatasetStage.ICA_FITTED,
            profile_name="extended-infomax-iclabel-v1",
            parent_version_id=request.parent_version_id,
            timeout_seconds=7200,
            status="fitted",
        )
        candidates = [f"IC{int(value)}" for value in output.result.get("candidate_components", [])]
        review = await _create_review(
            context,
            ReviewKind.ICA,
            {
                "dataset_version_id": output.dataset_version.version_id
                if output.dataset_version
                else None,
                "candidate_components": candidates,
                "probabilities": output.result.get("probabilities", []),
                "classes": output.result.get("classes", []),
            },
            parent_version_id=(
                output.dataset_version.version_id if output.dataset_version else None
            ),
            candidate_ids=candidates,
        )
        return output.model_copy(update={"review": review})


class ApplyIcaInput(ToolInput):
    path: str
    parent_version_id: str
    review_id: str
    proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class ApplyIcaDecisionTool:
    input_model = ApplyIcaInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="apply_ica_decision",
        description=(
            "Remove only user-approved ICA components and create an immutable clean dataset."
        ),
        input_schema=ApplyIcaInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        always_confirm=True,
        timeout_seconds=900,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = ApplyIcaInput.model_validate(tool_input)
        review = await require_approved_review(
            context,
            review_id=request.review_id,
            proposal_hash=request.proposal_hash,
            parent_version_id=request.parent_version_id,
            kind=ReviewKind.ICA,
        )
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.path,
            DatasetStage.ICA_FITTED,
            suffix="ica_fitted.set",
        )
        selected = [int(value.removeprefix("IC")) for value in review.selected_candidate_ids]
        return await _run_and_publish(
            context,
            self.runner,
            action="ica_apply",
            config={
                "path": str(context.workspace.resolve_relative(context.run_id, request.path)),
                "selected_components": selected,
            },
            stage=DatasetStage.ICA_CLEAN,
            profile_name="ica-decision-v1",
            parent_version_id=request.parent_version_id,
            timeout_seconds=900,
        )


class EpochProposalInput(ToolInput):
    path: str
    parent_version_id: str
    event_types: list[str] = Field(default_factory=lambda: ["21", "22", "23", "24", "25"])
    epoch_window_seconds: list[float] = Field(default_factory=lambda: [-0.2, 1.0])
    baseline_ms: list[float] = Field(default_factory=lambda: [-200.0, 0.0])
    amplitude_threshold_uv: float = Field(default=150, ge=20, le=1000)
    joint_probability_z: float = Field(default=5, ge=2, le=15)

    @field_validator("event_types")
    @classmethod
    def only_confirmed_ui_events(cls, values: list[str]) -> list[str]:
        allowed = {"21", "22", "23", "24", "25"}
        normalized = {
            "".join(character for character in value if character.isdigit()) for value in values
        }
        if not values or not normalized <= allowed:
            raise ValueError("ERP epoch events are restricted to confirmed UI codes 21-25")
        return values


class ProposeEpochsTool:
    input_model = EpochProposalInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="propose_epochs",
        description=(
            "Create objective bad-epoch candidates and QC evidence without deleting epochs."
        ),
        input_schema=EpochProposalInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=900,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = EpochProposalInput.model_validate(tool_input)
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.path,
            DatasetStage.ICA_CLEAN,
            suffix="ica_clean.set",
        )
        config = request.model_dump(exclude={"parent_version_id"})
        config["path"] = str(context.workspace.resolve_relative(context.run_id, request.path))
        artifacts, result = await _run_action_publish_evidence(
            context, self.runner, "epoch_propose", config, timeout_seconds=900
        )
        candidates = [f"epoch:{int(value)}" for value in result["candidate_epochs"]]
        review = await _create_review(
            context,
            ReviewKind.EPOCH,
            {
                **request.model_dump(),
                "candidate_epochs": candidates,
                "metrics": {
                    "max_abs_uv": result["max_abs_uv"],
                    "joint_probability_z": result["joint_probability_z"],
                    "abnormal_channel_fraction": result["abnormal_channel_fraction"],
                },
            },
            parent_version_id=request.parent_version_id,
            candidate_ids=candidates,
        )
        return PublishedStageOutput(
            status="proposal_created",
            review=review,
            result=result,
            artifacts=artifacts,
        )


class ApplyEpochInput(ToolInput):
    path: str
    parent_version_id: str
    review_id: str
    proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    tfr_window_seconds: list[float] = Field(default_factory=lambda: [-1.0, 1.5])


class ApplyEpochDecisionTool:
    input_model = ApplyEpochInput
    output_model = PublishedStageOutput
    spec = ToolSpec(
        name="apply_epoch_decision",
        description="Apply only approved bad-epoch exclusions and create ERP/TFR epoch datasets.",
        input_schema=ApplyEpochInput.model_json_schema(),
        output_schema=PublishedStageOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        always_confirm=True,
        timeout_seconds=1200,
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = ApplyEpochInput.model_validate(tool_input)
        review = await require_approved_review(
            context,
            review_id=request.review_id,
            proposal_hash=request.proposal_hash,
            parent_version_id=request.parent_version_id,
            kind=ReviewKind.EPOCH,
        )
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.path,
            DatasetStage.ICA_CLEAN,
            suffix="ica_clean.set",
        )
        proposal = review.proposal
        selected = [int(value.removeprefix("epoch:")) for value in review.selected_candidate_ids]
        output_suffix = ""
        if context.workspace.artifact_path(context.run_id, "epochs_erp_clean.set").exists():
            output_suffix = f"_{context.step_id.removeprefix('step_')[:8]}"
        config = {
            "path": str(context.workspace.resolve_relative(context.run_id, request.path)),
            "event_types": proposal["event_types"],
            "epoch_window_seconds": proposal["epoch_window_seconds"],
            "baseline_ms": proposal["baseline_ms"],
            "amplitude_threshold_uv": proposal["amplitude_threshold_uv"],
            "joint_probability_z": proposal["joint_probability_z"],
            "selected_epochs": selected,
            "tfr_window_seconds": request.tfr_window_seconds,
            "output_suffix": output_suffix,
        }
        return await _run_and_publish(
            context,
            self.runner,
            action="epoch_apply",
            config=config,
            stage=DatasetStage.EPOCHED,
            profile_name="epoch-decision-v1",
            parent_version_id=request.parent_version_id,
            timeout_seconds=1200,
        )


async def _create_review(
    context: ToolContext,
    kind: ReviewKind,
    proposal: dict[str, Any],
    *,
    parent_version_id: str | None = None,
    candidate_ids: list[str] | None = None,
) -> ReviewRequest:
    review = ReviewRequest(
        review_id=f"review_{uuid4().hex}",
        run_id=context.run_id,
        kind=kind,
        proposal_hash=_canonical_hash(proposal),
        parent_version_id=parent_version_id,
        proposal=proposal,
        candidate_ids=candidate_ids or [],
        created_by_step=context.step_id,
        created_at=utc_now(),
    )
    return await context.repository.create_review(review)


async def _require_version_artifact(
    context: ToolContext,
    version_id: str,
    path: str,
    stage: DatasetStage,
    *,
    suffix: str,
) -> DatasetVersion:
    version = await context.repository.get_dataset_version(version_id)
    if version.run_id != context.run_id or version.stage is not stage:
        raise WorkspaceError("Dataset parent does not belong to the required Run and stage")
    if path not in {artifact.relative_path for artifact in version.artifacts}:
        raise WorkspaceError("Dataset path is not an artifact of the declared parent version")
    if not path.endswith(suffix):
        raise WorkspaceError(f"Dataset path must target {suffix}")
    return version


def _ensure_review_values(review: ReviewRequest, config: dict[str, Any]) -> None:
    """Reject values that differ from the approved proposal unless explicitly overridden."""

    expected = dict(review.proposal)
    expected.update(review.config_overrides)
    mapping = {
        "analysis_highpass_hz": "analysis_highpass_hz",
        "analysis_lowpass_hz": "analysis_lowpass_hz",
        "ica_highpass_hz": "ica_highpass_hz",
        "ica_lowpass_hz": "ica_lowpass_hz",
        "reference": "reference_mode",
        "asr_enabled": "asr_enabled",
    }
    for proposal_key, config_key in mapping.items():
        raw = expected.get(proposal_key)
        if isinstance(raw, dict) and "value" in raw:
            raw = raw["value"]
        if raw is not None and raw != config.get(config_key):
            raise WorkspaceError(f"Applied {config_key} differs from the approved proposal")
    approved_candidates = set(review.selected_candidate_ids)
    if set(config.get("bad_channels", [])) != approved_candidates:
        raise WorkspaceError("Applied bad channels differ from the approved selection")


async def _run_and_publish(
    context: ToolContext,
    runner: MatlabRunner,
    *,
    action: str,
    config: dict[str, Any],
    stage: DatasetStage,
    profile_name: str,
    parent_version_id: str | None,
    timeout_seconds: float,
    status: Literal["applied", "fitted"] = "applied",
) -> PublishedStageOutput:
    artifacts, result = await _run_action_publish_evidence(
        context,
        runner,
        action,
        config,
        timeout_seconds=timeout_seconds,
    )
    if parent_version_id:
        source_hashes = (
            await context.repository.get_dataset_version(parent_version_id)
        ).source_hashes
    else:
        source_hashes = {}
        for path in config.get("paths", []):
            absolute, run_root = await asyncio.gather(
                asyncio.to_thread(Path(path).resolve),
                asyncio.to_thread(context.workspace.run_dir, context.run_id),
            )
            if not absolute.is_relative_to(run_root):
                raise WorkspaceError("Recording source is outside this run")
            relative = absolute.relative_to(run_root).as_posix()
            bundle = await asyncio.to_thread(
                EegDatasetBundle.resolve,
                context.workspace,
                context.run_id,
                relative,
            )
            source_hashes.update(bundle.source_hashes)
    version = DatasetVersion(
        version_id=f"version_{uuid4().hex}",
        run_id=context.run_id,
        stage=stage,
        parent_version_id=parent_version_id,
        profile_name=profile_name,
        config_hash=_canonical_hash(config),
        source_hashes=source_hashes,
        artifacts=artifacts,
        metadata=result,
        created_by_step=context.step_id,
        created_at=utc_now(),
    )
    await context.repository.add_dataset_version(version)
    return PublishedStageOutput(
        status=status,
        dataset_version=version,
        result=result,
        artifacts=artifacts,
    )


async def _run_action_publish_evidence(
    context: ToolContext,
    runner: MatlabRunner,
    action: str,
    config: dict[str, Any],
    *,
    timeout_seconds: float,
) -> tuple[list[ArtifactReference], dict[str, Any]]:
    token = uuid4().hex[:12]
    staging = context.workspace.staging_path(context.run_id, f"{action}-{token}")
    await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=False)
    try:
        return await _run_action_in_staging(
            context,
            runner,
            action,
            config,
            staging,
            timeout_seconds=timeout_seconds,
        )
    finally:
        await asyncio.to_thread(shutil.rmtree, staging, True)


async def _run_action_in_staging(
    context: ToolContext,
    runner: MatlabRunner,
    action: str,
    config: dict[str, Any],
    staging: Path,
    *,
    timeout_seconds: float,
) -> tuple[list[ArtifactReference], dict[str, Any]]:
    config_path = staging / "config.json"
    await asyncio.to_thread(
        config_path.write_text,
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result_path = await runner.workbench(
        action,
        config_path,
        staging,
        timeout_seconds=timeout_seconds,
    )
    result = json.loads(await asyncio.to_thread(result_path.read_text, encoding="utf-8"))
    raw_manifest = result.pop("output_manifest", [])
    manifest = [raw_manifest] if isinstance(raw_manifest, dict) else raw_manifest
    publications = [
        ArtifactPublication(
            source=config_path,
            name=f"{action}_config.json",
            artifact_type="json",
            description=f"{action} exact execution configuration",
        ),
        ArtifactPublication(
            source=result_path,
            name=f"{action}_result.json",
            artifact_type="json",
            description=f"{action} structured execution result",
        ),
    ]
    for item in manifest:
        name = str(item["name"])
        if name in {"config.json", result_path.name}:
            continue
        source = staging / name
        publications.append(
            ArtifactPublication(
                source=source,
                # Preserve the exact SET/FDT stem. EEGLAB stores the FDT
                # filename inside the SET file, so independently prefixing
                # publication names would create an unreadable dataset.
                name=name,
                artifact_type=source.suffix.lstrip("."),
                description=f"{action} output: {name}",
            )
        )
    publications = _retry_safe_publication_names(context, publications)
    published = await ArtifactPublisher(context.repository, context.workspace).publish(
        run_id=context.run_id,
        step_id=context.step_id,
        entries=publications,
    )
    references = [
        ArtifactReference(
            relative_path=artifact.relative_path,
            sha256=artifact.sha256,
            artifact_type=artifact.artifact_type,
        )
        for artifact in published
    ]
    await _register_visuals(context, published)
    return references, result


def _retry_safe_publication_names(
    context: ToolContext,
    publications: list[ArtifactPublication],
) -> list[ArtifactPublication]:
    """Keep immutable retry evidence without renaming linked SET/FDT pairs."""

    suffix = context.step_id.removeprefix("step_")[:8]
    renamed: list[ArtifactPublication] = []
    reserved: set[str] = set()
    for publication in publications:
        name = publication.name
        target = context.workspace.artifact_path(context.run_id, name)
        if (target.exists() or name in reserved) and Path(name).suffix.lower() not in {
            ".set",
            ".fdt",
        }:
            path = Path(name)
            name = f"{path.stem}_{suffix}{path.suffix}"
            counter = 2
            while (
                context.workspace.artifact_path(context.run_id, name).exists() or name in reserved
            ):
                name = f"{path.stem}_{suffix}_{counter}{path.suffix}"
                counter += 1
        renamed.append(
            ArtifactPublication(
                source=publication.source,
                name=name,
                artifact_type=publication.artifact_type,
                description=publication.description,
            )
        )
        reserved.add(name)
    return renamed


async def _register_visuals(context: ToolContext, artifacts: list[Any]) -> None:
    registered = False
    for artifact in artifacts:
        if artifact.artifact_type not in {"png", "jpg", "jpeg"}:
            continue
        media_type = "image/png" if artifact.artifact_type == "png" else "image/jpeg"
        await context.repository.add_visual_evidence(
            VisualEvidenceRef(
                visual_id=f"visual_{uuid4().hex}",
                run_id=context.run_id,
                source_kind="artifact",
                source_id=artifact.artifact_id,
                relative_path=artifact.relative_path,
                sha256=artifact.sha256,
                media_type=media_type,
                description=artifact.description,
                created_by_step=context.step_id,
                created_at=artifact.created_at,
            )
        )
        registered = True
    if registered:
        latest = (await context.repository.list_visual_evidence(context.run_id))[-4:]
        await context.repository.select_visual_evidence(
            context.run_id,
            [item.visual_id for item in latest],
        )
