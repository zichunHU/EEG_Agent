"""Model-agnostic planner and verifier contracts."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from eeg_agent.domain import (
    ActiveSkill,
    AgentStep,
    Observation,
    PlannerDecision,
    RunRecord,
    SkillSpec,
    ToolSpec,
    UploadedFile,
    UserInputRequest,
    VerificationDecision,
)


class ModelContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: RunRecord
    steps: list[AgentStep] = Field(default_factory=list)
    files: list[UploadedFile] = Field(default_factory=list)
    user_requests: list[UserInputRequest] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    skill_catalog: list[SkillSpec] = Field(default_factory=list)
    active_skills: list[ActiveSkill] = Field(default_factory=list)


class ModelClient(Protocol):
    async def plan(self, context: ModelContext) -> PlannerDecision:
        """Choose the next controlled action."""

    async def verify(
        self,
        context: ModelContext,
        decision: PlannerDecision,
        observation: Observation | None,
    ) -> VerificationDecision:
        """Assess whether the run should continue, pause, revise, or complete."""

    async def close(self) -> None:
        """Release network resources."""
