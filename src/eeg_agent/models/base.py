"""Model-agnostic planner and verifier contracts."""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class RagQueryRequest(BaseModel):
    """One LLM-selected literature retrieval request grounded in the current Run."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=10_000)
    purpose: str = Field(min_length=1, max_length=1_000)
    retrieval_strategy: Literal["fast", "graphrag"] = "fast"
    top_k: int = Field(default=6, ge=1, le=12)
    focus_conditions: list[str] = Field(default_factory=list, max_length=6)
    focus_components: list[str] = Field(default_factory=list, max_length=6)
    focus_frequency_bands: list[str] = Field(default_factory=list, max_length=6)


class RagRetrievalDecision(BaseModel):
    """Structured decision from the dedicated LLM RAG query planner."""

    model_config = ConfigDict(extra="forbid")

    reasoning_summary: str = Field(min_length=1, max_length=2_000)
    should_retrieve: bool
    request: RagQueryRequest | None = None

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if self.should_retrieve and self.request is None:
            raise ValueError("request is required when should_retrieve=true")
        if not self.should_retrieve and self.request is not None:
            raise ValueError("request must be null when should_retrieve=false")
        return self


class ModelClient(Protocol):
    async def plan(self, context: ModelContext) -> PlannerDecision:
        """Choose the next controlled action."""

    async def plan_rag_retrieval(
        self,
        context: ModelContext,
        *,
        max_queries_remaining: int,
        retrieval_required: bool,
        excluded_queries: list[str] | None = None,
    ) -> RagRetrievalDecision:
        """Decide whether another literature lookup is useful and, if so, compose it."""

    async def verify(
        self,
        context: ModelContext,
        decision: PlannerDecision,
        observation: Observation | None,
    ) -> VerificationDecision:
        """Assess whether the run should continue, pause, revise, or complete."""

    async def close(self) -> None:
        """Release network resources."""
