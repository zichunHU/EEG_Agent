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

    def to_goal(self) -> RunGoal:
        return RunGoal(goal=self.goal, audience=self.audience, constraints=self.constraints)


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


class HealthResponse(ApiModel):
    status: str
    database_schema: int
    model_provider: str
    model_configured: bool


class RuntimeModelUpdate(ApiModel):
    provider: Literal["openai_compatible"]
    base_url: str = Field(min_length=1, max_length=2_000)
    model: str = Field(min_length=1, max_length=500)
    api_key: SecretStr | None = None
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
