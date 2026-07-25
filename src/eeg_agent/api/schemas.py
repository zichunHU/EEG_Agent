"""HTTP request and response contracts."""

from __future__ import annotations

from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from eeg_agent.domain import (
    AgentStep,
    Artifact,
    PermissionDecision,
    PermissionRequest,
    PermissionScope,
    RunGoal,
    RunRecord,
    UploadedFile,
    UserInputRequest,
)


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunCreateRequest(ApiModel):
    goal: str = Field(min_length=1, max_length=10_000)
    audience: str | None = Field(default=None, max_length=500)
    constraints: dict[str, Any] = Field(default_factory=dict)
    max_turns: int = Field(default=20, ge=1, le=100)
    auto_allow_tools: set[str] = Field(default_factory=set)
    permission_mode: Literal["manual", "auto"] = "manual"

    def to_goal(self) -> RunGoal:
        # Keep the execution policy in the persisted run goal rather than in browser state.
        # This also keeps existing SQLite databases compatible: `goal_json` is already
        # an auditable, per-run payload.
        constraints = {**self.constraints, "permission_mode": self.permission_mode}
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


class UploadResponse(ApiModel):
    files: list[UploadedFile]


class EegInfoResponse(ApiModel):
    run_id: str
    file_id: str
    file_name: str
    channel_names: list[str]
    channel_count: int = Field(ge=1)
    sampling_rate: float = Field(gt=0)
    duration: float = Field(gt=0)
    sample_count: int = Field(ge=1)
    unit: Literal["µV"] = "µV"


class EegRawResponse(ApiModel):
    run_id: str
    file_id: str
    channel_names: list[str]
    sampling_rate: float = Field(gt=0)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    sample_count: int = Field(ge=1)
    unit: Literal["µV"] = "µV"
    data: list[list[float | None]]


class HealthResponse(ApiModel):
    status: str
    database_schema: int
    model_provider: str
    model_configured: bool


class RuntimeModelUpdate(ApiModel):
    provider: Literal["deepseek"]
    base_url: str = Field(min_length=1, max_length=2_000)
    model: str = Field(min_length=1, max_length=500)
    api_key: SecretStr | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=8_000, ge=1, le=384_000)
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    retries: int = Field(default=3, ge=1, le=10)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("base_url must not contain credentials")
        return value.rstrip("/")
