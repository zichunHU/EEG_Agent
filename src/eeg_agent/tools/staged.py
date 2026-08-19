"""Concrete, review-gated EEGLAB processing stages."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.canonical import review_execution_hash
from eeg_agent.datasets import EegDatasetBundle
from eeg_agent.domain import (
    ArtifactReference,
    DatasetStage,
    DatasetVersion,
    EventType,
    PermissionLevel,
    ReviewKind,
    ReviewRequest,
    ToolSpec,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.paradigms import (
    ParadigmRegistry,
    default_paradigm_registry,
    normalize_event_code,
)
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext, resolve_run_paradigm
from .builtins import ToolInput
from .matlab import MatlabOutputCallback, MatlabRunner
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

    def __init__(
        self,
        runner: MatlabRunner,
        paradigms: ParadigmRegistry | None = None,
    ) -> None:
        self.runner = runner
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = RecordingPlanInput.model_validate(tool_input)
        run = await context.repository.get_run(context.run_id)
        paradigm = self.paradigms.get(run.goal.constraints.paradigm_id)
        if request.review_id is not None:
            review = await require_approved_review(
                context,
                review_id=request.review_id,
                proposal_hash=request.proposal_hash or "",
                parent_version_id=None,
                kind=ReviewKind.RECORDING,
            )
            approved = {**review.proposal, **review.config_overrides}
            approved_paths = list(approved.get("paths", []))
            approved_crops = [int(value) for value in approved.get("crop_end_samples", [])]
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
                "paradigm_id": paradigm.paradigm_id,
                "paradigm_hash": paradigm.config_hash,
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
                {
                    "paths": absolute_paths,
                    "event_types": paradigm.analysis_event_codes,
                    "response_events": [
                        *paradigm.responses.correct,
                        *paradigm.responses.incorrect,
                    ],
                    "crop_after_balanced_block": (paradigm.recording.crop_after_balanced_block),
                    "block_boundary_events": (paradigm.recording.block_boundary_events),
                },
                timeout_seconds=900,
            )
            crop_end_samples = [
                int(value) for value in probe_result.get("suggested_crop_end_samples", [])
            ]
        proposal = {
            "paths": request.paths,
            "crop_end_samples": crop_end_samples,
            "operation": "crop_merge",
            "paradigm_id": paradigm.paradigm_id,
            "paradigm_hash": paradigm.config_hash,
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
    # Empty means the selected reference mode determines the channels.  In
    # particular, average/keep_existing must not silently inject TP9/TP10 when
    # the approved proposal explicitly selected no reference channels.
    reference_channels: list[str] = Field(default_factory=list)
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
        approved_source = review.config_overrides.get(
            "source_path", review.proposal.get("source_path")
        )
        if approved_source is not None and approved_source != request.path:
            raise WorkspaceError("Continuous input path differs from the approved proposal")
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


_RUNICA_STEP_PATTERN = re.compile(r"\bstep\s+(\d+)\s+-", re.IGNORECASE)
_ICA_INPUT_PATTERN = re.compile(
    r"\[ICA\]\s+input\s+channels=(\d+)\s+points=(\d+)\s+"
    r"sampling_rate_hz=([0-9.eE+-]+)\s+max_iterations=(\d+)",
    re.IGNORECASE,
)


class _IcaProgressReporter:
    """Translate streamed MATLAB/runica lines into durable Run events."""

    def __init__(self, context: ToolContext) -> None:
        self.context = context
        self.started_monotonic = time.monotonic()
        self.started_at = utc_now().isoformat()
        self.iteration: int | None = None
        self.max_iterations = 512
        self.channel_count: int | None = None
        self.point_count: int | None = None
        self.sampling_rate_hz: float | None = None

    @property
    def completion_status(self) -> str:
        if self.iteration is None:
            return "completed"
        if self.iteration >= self.max_iterations:
            return "max_iterations_reached"
        return "converged"

    async def emit(self, *, status: str, message: str) -> None:
        await self.context.repository.append_event(
            self.context.run_id,
            EventType.FIT_ICA_PROGRESS,
            {
                "step_id": self.context.step_id,
                "tool_name": "fit_ica",
                "started_at": self.started_at,
                "elapsed_time": round(time.monotonic() - self.started_monotonic, 3),
                "iteration": self.iteration,
                "max_iterations": self.max_iterations,
                "status": status,
                "channel_count": self.channel_count,
                "point_count": self.point_count,
                "sampling_rate_hz": self.sampling_rate_hz,
                "message": message[-1_000:],
            },
        )

    async def handle_output(self, line: str) -> None:
        input_match = _ICA_INPUT_PATTERN.search(line)
        if input_match:
            self.channel_count = int(input_match.group(1))
            self.point_count = int(input_match.group(2))
            self.sampling_rate_hz = float(input_match.group(3))
            self.max_iterations = int(input_match.group(4))
            await self.emit(status="running", message=line)
            return

        step_match = _RUNICA_STEP_PATTERN.search(line)
        if step_match:
            self.iteration = int(step_match.group(1))
            await self.emit(status="running", message=line)
            return

        lowered = line.lower()
        if "quitting" in lowered:
            await self.emit(status="not_converged", message=line)
        elif line.startswith("[ICA] started_at=") or "beginning ica training" in lowered:
            await self.emit(status="starting", message=line)
        elif line.startswith("[ICA] completed"):
            await self.emit(status=self.completion_status, message=line)


def _normalize_component_numbers(value: Any) -> list[int]:
    """Normalize MATLAB IC candidate output to a list of integer component IDs.

    MATLAB/EEGLAB JSON output may encode a single candidate as a scalar, while
    other runners emit an array or a comma-separated string.  Keeping this
    normalization at the tool boundary lets the review workflow consume one
    stable representation without changing the ICA algorithm or result schema.
    """

    if value is None:
        return []
    if isinstance(value, str):
        raw_values: list[Any] = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        raw_values = list(value)
    else:
        raw_values = [value]

    normalized: list[int] = []
    for raw_value in raw_values:
        if isinstance(raw_value, str):
            token = raw_value.strip()
            if token.upper().startswith("IC"):
                token = token[2:].strip()
            if not token:
                continue
            raw_value = token
        try:
            normalized.append(int(raw_value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid ICA component identifier: {raw_value!r}") from exc
    return normalized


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

    DEFAULT_EXCLUDED_CHANNELS = ("HEO", "VEO", "EKG", "EMG", "Trigger")

    def __init__(
        self,
        runner: MatlabRunner,
        *,
        resample_rate_hz: float = 250.0,
    ) -> None:
        self.runner = runner
        if resample_rate_hz <= 0:
            raise ValueError("ICA resample rate must be positive")
        self.resample_rate_hz = float(resample_rate_hz)

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = FitIcaInput.model_validate(tool_input)
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.analysis_path,
            DatasetStage.CONTINUOUS,
            suffix="continuous_analysis.set",
        )
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.ica_path,
            DatasetStage.CONTINUOUS,
            suffix="continuous_ica.set",
        )
        config = request.model_dump(exclude={"parent_version_id"})
        config.update(
            {
                "resample_rate_hz": self.resample_rate_hz,
                "excluded_channels": list(self.DEFAULT_EXCLUDED_CHANNELS),
            }
        )
        for field in ("analysis_path", "ica_path"):
            config[field] = str(context.workspace.resolve_relative(context.run_id, config[field]))
        progress = _IcaProgressReporter(context)
        await progress.emit(status="starting", message="Starting the ICA MATLAB action")
        try:
            output = await _run_and_publish(
                context,
                self.runner,
                action="ica_fit",
                config=config,
                stage=DatasetStage.ICA_FITTED,
                profile_name="extended-infomax-iclabel-v2",
                parent_version_id=request.parent_version_id,
                timeout_seconds=7200,
                status="fitted",
                output_callback=progress.handle_output,
            )
        except (Exception, asyncio.CancelledError):
            await progress.emit(status="failed", message="ICA MATLAB action did not complete")
            raise
        await progress.emit(status=progress.completion_status, message="ICA result was published")
        candidate_numbers = _normalize_component_numbers(output.result.get("candidate_components"))
        candidates = [f"IC{value}" for value in candidate_numbers]
        review = await _create_review(
            context,
            ReviewKind.ICA,
            {
                "dataset_version_id": output.dataset_version.version_id
                if output.dataset_version
                else None,
                "path": next(
                    (
                        artifact.relative_path
                        for artifact in output.artifacts
                        if artifact.relative_path.endswith("ica_fitted.set")
                    ),
                    None,
                ),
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
        if review.config_overrides:
            raise WorkspaceError("ICA decision parameters require a fresh reviewed proposal")
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.path,
            DatasetStage.ICA_FITTED,
            suffix="ica_fitted.set",
        )
        selected = [int(value.removeprefix("IC")) for value in review.selected_candidate_ids]
        if review.proposal.get("path") != request.path:
            raise WorkspaceError("ICA input path differs from the approved proposal")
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
    event_types: list[str] | None = None
    epoch_window_seconds: list[float] | None = Field(default=None, min_length=2, max_length=2)
    baseline_ms: list[float] | None = Field(default=None, min_length=2, max_length=2)
    amplitude_threshold_uv: float = Field(default=150, ge=20, le=1000)
    joint_probability_z: float = Field(default=5, ge=2, le=15)

    @field_validator("event_types")
    @classmethod
    def require_events_when_supplied(cls, values: list[str] | None) -> list[str] | None:
        if values is not None and not values:
            raise ValueError("event_types cannot be empty when supplied")
        return values

    @model_validator(mode="after")
    def validate_scientific_windows(self) -> EpochProposalInput:
        if self.epoch_window_seconds is not None:
            start, end = self.epoch_window_seconds
            if start >= end:
                raise ValueError("epoch_window_seconds must increase")
            if self.baseline_ms is not None and (
                self.baseline_ms[0] < start * 1_000 or self.baseline_ms[1] > end * 1_000
            ):
                raise ValueError("baseline_ms must be inside the epoch window")
        if self.baseline_ms is not None and self.baseline_ms[0] >= self.baseline_ms[1]:
            raise ValueError("baseline_ms must increase")
        return self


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

    def __init__(
        self,
        runner: MatlabRunner,
        paradigms: ParadigmRegistry | None = None,
    ) -> None:
        self.runner = runner
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = EpochProposalInput.model_validate(tool_input)
        paradigm = await resolve_run_paradigm(context, self.paradigms)
        event_types = [
            normalize_event_code(value)
            for value in (request.event_types or paradigm.analysis_event_codes)
        ]
        unknown = set(event_types) - set(paradigm.analysis_event_codes)
        if unknown:
            raise WorkspaceError(
                f"Epoch events are not defined by paradigm {paradigm.paradigm_id}: "
                f"{sorted(unknown)}"
            )
        epoch_window_seconds = request.epoch_window_seconds or list(
            paradigm.erp.epoch_window_seconds
        )
        baseline_ms = request.baseline_ms or [
            value * 1_000 for value in paradigm.erp.baseline_window_seconds
        ]
        await _require_version_artifact(
            context,
            request.parent_version_id,
            request.path,
            DatasetStage.ICA_CLEAN,
            suffix="ica_clean.set",
        )
        config = request.model_dump(exclude={"parent_version_id"})
        config.update(
            {
                "event_types": event_types,
                "attach_response_metadata": paradigm.responses.attach_to_condition_epochs,
                "epoch_window_seconds": epoch_window_seconds,
                "baseline_ms": baseline_ms,
                "paradigm_id": paradigm.paradigm_id,
                "paradigm_hash": paradigm.config_hash,
            }
        )
        if paradigm.responses.attach_to_condition_epochs:
            config.update(
                {
                    "correct_response_events": paradigm.responses.correct,
                    "incorrect_response_events": paradigm.responses.incorrect,
                    "trial_boundary_events": paradigm.responses.boundary,
                }
            )
        config["path"] = str(context.workspace.resolve_relative(context.run_id, request.path))
        artifacts, result = await _run_action_publish_evidence(
            context, self.runner, "epoch_propose", config, timeout_seconds=900
        )
        raw_candidates = result["candidate_epochs"]
        candidate_values = raw_candidates if isinstance(raw_candidates, list) else [raw_candidates]
        candidates = [f"epoch:{int(value)}" for value in candidate_values]
        review = await _create_review(
            context,
            ReviewKind.EPOCH,
            {
                **config,
                "path": request.path,
                "parent_version_id": request.parent_version_id,
                "candidate_epochs": candidates,
                "metrics": {
                    "max_abs_uv": result["max_abs_uv"],
                    "joint_probability_z": result["joint_probability_z"],
                    "abnormal_channel_fraction": result["abnormal_channel_fraction"],
                },
                "tfr_window_seconds": list(paradigm.tfr.epoch_window_seconds),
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

    def __init__(
        self,
        runner: MatlabRunner,
        paradigms: ParadigmRegistry | None = None,
    ) -> None:
        self.runner = runner
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> PublishedStageOutput:
        request = ApplyEpochInput.model_validate(tool_input)
        paradigm = await resolve_run_paradigm(context, self.paradigms)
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
        proposal = {**review.proposal, **review.config_overrides}
        if proposal.get("path") != request.path:
            raise WorkspaceError("Epoch input path differs from the approved proposal")
        if proposal.get("paradigm_id") not in {None, paradigm.paradigm_id}:
            raise WorkspaceError("Approved epoch proposal belongs to a different paradigm")
        selected = [int(value.removeprefix("epoch:")) for value in review.selected_candidate_ids]
        validated = EpochProposalInput.model_validate(
            {
                "path": request.path,
                "parent_version_id": request.parent_version_id,
                "event_types": proposal["event_types"],
                "epoch_window_seconds": proposal["epoch_window_seconds"],
                "baseline_ms": proposal["baseline_ms"],
                "amplitude_threshold_uv": proposal["amplitude_threshold_uv"],
                "joint_probability_z": proposal["joint_probability_z"],
            }
        )
        tfr_window = list(proposal["tfr_window_seconds"])
        if len(tfr_window) != 2 or tfr_window[0] >= tfr_window[1]:
            raise WorkspaceError("Approved TFR epoch window is invalid")
        output_suffix = ""
        if context.workspace.artifact_path(context.run_id, "epochs_erp_clean.set").exists():
            output_suffix = f"_{context.step_id.removeprefix('step_')[:8]}"
        config = {
            "path": str(context.workspace.resolve_relative(context.run_id, request.path)),
            "event_types": validated.event_types,
            "attach_response_metadata": proposal.get(
                "attach_response_metadata", paradigm.responses.attach_to_condition_epochs
            ),
            "epoch_window_seconds": validated.epoch_window_seconds,
            "baseline_ms": validated.baseline_ms,
            "amplitude_threshold_uv": validated.amplitude_threshold_uv,
            "joint_probability_z": validated.joint_probability_z,
            "selected_epochs": selected,
            "tfr_window_seconds": tfr_window,
            "paradigm_id": paradigm.paradigm_id,
            "paradigm_hash": paradigm.config_hash,
            "output_suffix": output_suffix,
        }
        if config["attach_response_metadata"]:
            config.update(
                {
                    "correct_response_events": paradigm.responses.correct,
                    "incorrect_response_events": paradigm.responses.incorrect,
                    "trial_boundary_events": paradigm.responses.boundary,
                }
            )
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
        execution_config_hash=review_execution_hash(
            proposal=proposal,
            selected_candidate_ids=[],
            config_overrides={},
        ),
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
    references = {artifact.relative_path: artifact for artifact in version.artifacts}
    if path not in references:
        raise WorkspaceError("Dataset path is not an artifact of the declared parent version")
    if not path.endswith(suffix):
        raise WorkspaceError(f"Dataset path must target {suffix}")
    reference = references[path]
    registered = {
        artifact.relative_path: artifact
        for artifact in await context.repository.list_artifacts(context.run_id)
    }.get(path)
    if registered is None or registered.sha256 != reference.sha256:
        raise WorkspaceError("Dataset artifact registration does not match its parent version")
    resolved = context.workspace.resolve_relative(context.run_id, path)

    def file_hash() -> str:
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    if await asyncio.to_thread(file_hash) != reference.sha256:
        raise WorkspaceError("Dataset artifact content hash does not match its parent version")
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
        "auxiliary_channels": "auxiliary_channels",
    }
    for proposal_key, config_key in mapping.items():
        raw = expected.get(proposal_key)
        if isinstance(raw, dict) and "value" in raw:
            raw = raw["value"]
        if raw is not None and raw != config.get(config_key):
            raise WorkspaceError(f"Applied {config_key} differs from the approved proposal")
    approved_candidates = set(review.selected_candidate_ids)
    # The web review card permits approving the proposal without selecting
    # individual candidates.  In that case the explicit approval means the
    # proposal's complete candidate set, while any non-empty selection remains
    # authoritative and is still checked exactly.
    if not approved_candidates and review.candidate_ids:
        approved_candidates = set(review.candidate_ids)
    if set(config.get("bad_channels", [])) != approved_candidates:
        raise WorkspaceError("Applied bad channels differ from the approved selection")
    defaults = review.proposal.get("execution_defaults", {})
    for key in ("reference_channels", "asr_burst_criterion"):
        expected_value = review.config_overrides.get(key, defaults.get(key))
        if expected_value is not None and expected_value != config.get(key):
            raise WorkspaceError(f"Applied {key} differs from the approved proposal")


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
    output_callback: MatlabOutputCallback | None = None,
) -> PublishedStageOutput:
    artifacts, result = await _run_action_publish_evidence(
        context,
        runner,
        action,
        config,
        timeout_seconds=timeout_seconds,
        output_callback=output_callback,
    )
    if parent_version_id:
        parent = await context.repository.get_dataset_version(parent_version_id)
        if parent.run_id != context.run_id:
            raise WorkspaceError("Dataset parent belongs to another Run")
        source_hashes = parent.source_hashes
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
    output_callback: MatlabOutputCallback | None = None,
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
            output_callback=output_callback,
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
    output_callback: MatlabOutputCallback | None = None,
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
        output_callback=output_callback,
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
