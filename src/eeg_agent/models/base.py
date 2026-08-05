"""Model-agnostic planner and verifier contracts."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from eeg_agent.domain import (
    ActiveSkill,
    AgentStep,
    DatasetVersion,
    Observation,
    PlannerDecision,
    ReviewRequest,
    RunRecord,
    SkillSpec,
    ToolSpec,
    UploadedFile,
    UserInputRequest,
    VerificationDecision,
)
from eeg_agent.paradigms import ParadigmConfig


class ModelVisualInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visual_id: str
    media_type: Literal["image/png", "image/jpeg"]
    data_url: str
    description: str


class ModelContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: RunRecord
    steps: list[AgentStep] = Field(default_factory=list)
    files: list[UploadedFile] = Field(default_factory=list)
    user_requests: list[UserInputRequest] = Field(default_factory=list)
    tools: list[ToolSpec] = Field(default_factory=list)
    skill_catalog: list[SkillSpec] = Field(default_factory=list)
    active_skills: list[ActiveSkill] = Field(default_factory=list)
    dataset_versions: list[DatasetVersion] = Field(default_factory=list)
    reviews: list[ReviewRequest] = Field(default_factory=list)
    visual_inputs: list[ModelVisualInput] = Field(default_factory=list, max_length=4)
    paradigm: ParadigmConfig | None = None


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
