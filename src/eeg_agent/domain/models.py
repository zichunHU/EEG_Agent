"""Validated data contracts for the autonomous harness."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunStatus(StrEnum):
    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    NEED_PERMISSION = "need_permission"
    NEED_USER_INPUT = "need_user_input"
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    FAILED = "failed"
    MAX_TURNS_REACHED = "max_turns_reached"
    CANCELLED = "cancelled"


TERMINAL_RUN_STATUSES = {
    RunStatus.COMPLETED,
    RunStatus.FAILED,
    RunStatus.MAX_TURNS_REACHED,
    RunStatus.CANCELLED,
}


class PlanAction(StrEnum):
    ACTIVATE_SKILL = "activate_skill"
    TOOL = "tool"
    ASK_USER = "ask_user"
    FINISH = "finish"


class VerificationStatus(StrEnum):
    CONTINUE = "continue"
    COMPLETE = "complete"
    ASK_USER = "ask_user"
    REVISE = "revise"


class PermissionLevel(StrEnum):
    AUTO = "auto"
    CONFIGURABLE = "configurable"
    CONFIRM = "confirm"
    DENY = "deny"


class PermissionStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class PermissionDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class PermissionScope(StrEnum):
    ONCE = "once"
    RUN = "run"


class UserInputStatus(StrEnum):
    PENDING = "pending"
    ANSWERED = "answered"


class ObservationStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    DENIED = "denied"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CapabilityAvailability(StrEnum):
    AVAILABLE = "available"
    UNCONFIGURED = "unconfigured"
    UNAVAILABLE = "unavailable"


class EventType(StrEnum):
    RUN_CREATED = "run.created"
    RUN_STATUS_CHANGED = "run.status_changed"
    MODEL_INVOKED = "model.invoked"
    PLAN_CREATED = "plan.created"
    SKILL_ACTIVATED = "skill.activated"
    PERMISSION_REQUESTED = "permission.requested"
    PERMISSION_DECIDED = "permission.decided"
    PERMISSION_AUTO_GRANTED = "permission.auto_granted"
    TOOL_STARTED = "tool.started"
    TOOL_COMPLETED = "tool.completed"
    TOOL_FAILED = "tool.failed"
    VERIFICATION_COMPLETED = "verification.completed"
    USER_INPUT_REQUESTED = "user_input.requested"
    USER_INPUT_RECEIVED = "user_input.received"
    FILE_UPLOADED = "file.uploaded"
    ARTIFACT_CREATED = "artifact.created"


class RunGoal(DomainModel):
    goal: str = Field(min_length=1, max_length=10_000)
    audience: str | None = Field(default=None, max_length=500)
    constraints: dict[str, Any] = Field(default_factory=dict)


class RunRecord(DomainModel):
    run_id: str
    goal: RunGoal
    status: RunStatus
    max_turns: int = Field(ge=1, le=100)
    turn_count: int = Field(ge=0)
    auto_allow_tools: set[str] = Field(default_factory=set)
    final_response: str | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class PlannerDecision(DomainModel):
    reasoning_summary: str = Field(min_length=1, max_length=2_000)
    action: PlanAction
    skill_name: str | None = Field(default=None, max_length=64)
    tool_name: str | None = None
    tool_input: dict[str, Any] = Field(default_factory=dict)
    question: str | None = Field(default=None, max_length=5_000)
    final_response: str | None = Field(default=None, max_length=100_000)
    expected_observation: str | None = Field(default=None, max_length=2_000)
    risk_level: RiskLevel = RiskLevel.LOW

    @model_validator(mode="after")
    def validate_action_fields(self) -> Self:
        if self.action is PlanAction.ACTIVATE_SKILL and not self.skill_name:
            raise ValueError("skill_name is required for an activate_skill action")
        if self.action is PlanAction.TOOL and not self.tool_name:
            raise ValueError("tool_name is required for a tool action")
        if self.action is PlanAction.ASK_USER and not self.question:
            raise ValueError("question is required for an ask_user action")
        if self.action is PlanAction.FINISH and not self.final_response:
            raise ValueError("final_response is required for a finish action")
        return self


class VerificationDecision(DomainModel):
    status: VerificationStatus
    reasoning_summary: str = Field(min_length=1, max_length=2_000)
    missing_requirements: list[str] = Field(default_factory=list)
    question: str | None = Field(default=None, max_length=5_000)
    revision_guidance: str | None = Field(default=None, max_length=5_000)
    final_response: str | None = Field(default=None, max_length=100_000)

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        if self.status is VerificationStatus.ASK_USER and not self.question:
            raise ValueError("question is required when verifier asks the user")
        return self


class Observation(DomainModel):
    status: ObservationStatus
    content: Any = None
    error_code: str | None = None
    message: str | None = None
    truncated: bool = False
    result_bytes: int = Field(default=0, ge=0)


class ToolSpec(DomainModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    description: str = Field(min_length=1, max_length=2_000)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    permission_level: PermissionLevel
    max_result_size: int = Field(default=20_000, ge=1)
    timeout_seconds: float = Field(default=60.0, gt=0)
    required_skill: str | None = None
    always_confirm: bool = False
    required_successful_tool: str | None = None
    include_defaults_in_permission: bool = False


class SkillSpec(DomainModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{1,63}$")
    description: str = Field(min_length=1, max_length=2_000)
    allowed_tools: list[str] = Field(default_factory=list)


class ActiveSkill(DomainModel):
    name: str
    description: str
    allowed_tools: list[str] = Field(default_factory=list)
    instructions: str = Field(min_length=1)


class CapabilityStatus(DomainModel):
    name: str
    status: CapabilityAvailability
    detail: str


class AgentStep(DomainModel):
    step_id: str
    run_id: str
    sequence: int = Field(ge=1)
    plan: PlannerDecision
    observation: Observation | None = None
    verification: VerificationDecision | None = None
    created_at: datetime
    updated_at: datetime


class PermissionRequest(DomainModel):
    request_id: str
    run_id: str
    step_id: str
    tool_name: str
    tool_input: dict[str, Any]
    input_hash: str
    reason: str
    risk_level: RiskLevel
    status: PermissionStatus = PermissionStatus.PENDING
    decision: PermissionDecision | None = None
    scope: PermissionScope | None = None
    feedback: str | None = None
    processed: bool = False
    created_at: datetime
    decided_at: datetime | None = None


class UserInputRequest(DomainModel):
    request_id: str
    run_id: str
    step_id: str
    question: str
    status: UserInputStatus = UserInputStatus.PENDING
    answer: str | None = None
    created_at: datetime
    answered_at: datetime | None = None


class UploadedFile(DomainModel):
    file_id: str
    run_id: str
    original_name: str
    relative_path: str
    size_bytes: int = Field(ge=0)
    sha256: str
    media_type: str | None = None
    created_at: datetime


class Artifact(DomainModel):
    artifact_id: str
    run_id: str
    artifact_type: str
    relative_path: str
    created_by_step: str | None = None
    description: str
    size_bytes: int = Field(ge=0)
    sha256: str
    created_at: datetime


class AgentEvent(DomainModel):
    event_id: int = Field(ge=1)
    run_id: str
    event_type: EventType
    payload: dict[str, Any]
    created_at: datetime
