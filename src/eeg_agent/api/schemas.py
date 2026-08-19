"""HTTP request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from eeg_agent.domain import (
    AgentStep,
    Artifact,
    DatasetVersion,
    PermissionDecision,
    PermissionRequest,
    PermissionScope,
    ReviewDecisionInput,
    ReviewRequest,
    RunConstraints,
    RunGoal,
    RunRecord,
    UploadedFile,
    UserInputRequest,
    VisionConsent,
    VisualEvidenceRef,
)
from eeg_agent.paradigms import ParadigmConfig
from rag.models import RetrievalFilters, RunAnalysisContext


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCreateRequest(ApiModel):
    goal: str = Field(min_length=1, max_length=10_000)
    audience: str | None = Field(default=None, max_length=500)
    constraints: RunConstraints = Field(default_factory=RunConstraints)
    max_turns: int = Field(default=30, ge=1, le=100)
    auto_allow_tools: set[str] = Field(default_factory=set)
    permission_mode: Literal["manual", "auto"] = "auto"

    def to_goal(self) -> RunGoal:
        # Keep the execution policy in the persisted run goal rather than in browser state.
        # This also keeps existing SQLite databases compatible: `goal_json` is already
        # an auditable, per-run payload.
        constraints = self.constraints.model_copy(update={"permission_mode": self.permission_mode})
        return RunGoal(goal=self.goal, audience=self.audience, constraints=constraints)


class ContinueRequest(ApiModel):
    max_steps: int | None = Field(default=None, ge=1, le=20)


class PermissionDecisionRequest(ApiModel):
    decision: PermissionDecision
    scope: PermissionScope | None = None
    feedback: str | None = Field(default=None, max_length=5_000)

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.decision is PermissionDecision.APPROVE and self.scope is None:
            self.scope = PermissionScope.ONCE
        if self.decision is PermissionDecision.REJECT and self.scope is not None:
            raise ValueError("scope is only valid when approving")
        return self


class UserInputAnswer(ApiModel):
    request_id: str
    answer: str = Field(min_length=1, max_length=20_000)


class AcceptedResponse(ApiModel):
    run_id: str
    status: str = "queued"


class RunDetail(ApiModel):
    run: RunRecord
    pending_permission: PermissionRequest | None = None
    pending_user_input: UserInputRequest | None = None
    files: list[UploadedFile] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    active_skills: list[str] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    dataset_versions: list[DatasetVersion] = Field(default_factory=list)
    reviews: list[ReviewRequest] = Field(default_factory=list)
    visual_evidence: list[VisualEvidenceRef] = Field(default_factory=list)
    vision_consent: VisionConsent | None = None
    paradigm: ParadigmConfig


class ReviewDecisionRequest(ReviewDecisionInput):
    pass


class VisualSelectionRequest(ApiModel):
    visual_ids: list[str] = Field(default_factory=list, max_length=4)


class VisionConsentRequest(ApiModel):
    profile_id: str = Field(min_length=1, max_length=200)
    source_kinds: set[Literal["upload", "artifact"]] = Field(min_length=1)


class UploadResponse(ApiModel):
    files: list[UploadedFile]


class EegInfoResponse(ApiModel):
    run_id: str
    file_id: str
    file_name: str
    channel_names: list[str]
    channel_types: list[str]
    channel_units: list[str]
    channel_count: int = Field(ge=1)
    eeg_channel_count: int = Field(ge=0)
    auxiliary_channel_count: int = Field(ge=0)
    sampling_rate: float = Field(gt=0)
    duration: float = Field(gt=0)
    sample_count: int = Field(ge=1)


class EegRawResponse(ApiModel):
    run_id: str
    file_id: str
    channel_names: list[str]
    channel_types: list[str]
    channel_units: list[str]
    sampling_rate: float = Field(gt=0)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    sample_count: int = Field(ge=1)
    data: list[list[float | None]]


class HealthResponse(ApiModel):
    status: str
    database_schema: int
    model_provider: str
    model_configured: bool


class RagFeatureToggleRequest(ApiModel):
    enabled: bool


class RagRetrieveProbeRequest(ApiModel):
    """Read-only diagnostic request using the same client path as the Agent tool."""

    query: str = Field(
        default="EEG ERP component interpretation connectivity probe",
        min_length=1,
        max_length=2_000,
    )
    top_k: int = Field(default=1, ge=1, le=12)
    retrieval_strategy: Literal["fast", "graphrag"] = "fast"
    filters: RetrievalFilters | None = None
    run_context: RunAnalysisContext | None = None
    include_bundle: bool = False


class RagRetrieveProbeResponse(ApiModel):
    """Connectivity/retrieval result for local or HTTP RAG diagnostics."""

    ok: bool
    reachable: bool
    enabled: bool
    transport: Literal["local", "http"]
    upstream: str
    operation_id: str | None = None
    latency_ms: int = Field(ge=0)
    retrieve_status: Literal["ready", "partial", "not_ready"] | None = None
    passage_count: int = Field(default=0, ge=0)
    citation_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    detail: str
    error_code: str | None = None
    http_status: int | None = None
    retryable: bool = False
    bundle: dict[str, Any] | None = None


class RunDeleteRequest(ApiModel):
    mode: Literal["selected", "all"]
    run_ids: list[str] = Field(default_factory=list, max_length=10_000)
    confirmation: str | None = None

    @model_validator(mode="after")
    def validate_delete_mode(self) -> Self:
        if self.mode == "selected":
            if not self.run_ids:
                raise ValueError("run_ids is required for selected deletion")
            if self.confirmation is not None:
                raise ValueError("confirmation is only valid for deleting all history")
        else:
            if self.run_ids:
                raise ValueError("run_ids must be empty when deleting all history")
            if self.confirmation != "清空全部":
                raise ValueError('confirmation must exactly match "清空全部"')
        return self


class RunDeleteResponse(ApiModel):
    deleted_run_ids: list[str]
    deleted_count: int
    reclaimed_bytes: int
    warnings: list[str] = Field(default_factory=list)


class ModelProfileWrite(ApiModel):
    name: str = Field(min_length=1, max_length=100)
    base_url: str = Field(min_length=1, max_length=2_000)
    model: str = Field(min_length=1, max_length=500)
    api_key: SecretStr | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=8_000, ge=1, le=384_000)
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    retries: int = Field(default=3, ge=1, le=10)
    input_modalities: set[Literal["text", "image"]] = {"text"}

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("base_url must not contain credentials")
        normalized = value.rstrip("/")
        suffix = "/chat/completions"
        return normalized[: -len(suffix)] if normalized.endswith(suffix) else normalized


class ModelProfilePublic(ApiModel):
    profile_id: str
    name: str
    base_url: str
    model: str
    has_api_key: bool
    temperature: float
    max_tokens: int
    timeout_seconds: float
    retries: int
    input_modalities: list[Literal["text", "image"]]
    verified_modalities: list[Literal["text", "image"]]
    last_verified_at: datetime | None = None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ModelProfileCatalog(ApiModel):
    active_profile_id: str | None
    runtime: dict[str, Any]
    profiles: list[ModelProfilePublic]


class ModelProfileActivation(ApiModel):
    profile_id: str | None


class ModelConnectionTestResponse(ApiModel):
    ok: Literal[True] = True
    model: str
    latency_ms: int
    token_parameter: Literal["max_completion_tokens", "max_tokens"]
    tested_modalities: list[Literal["text", "image"]]
    vision_verified: bool


class ModelListResponse(ApiModel):
    models: list[str]
