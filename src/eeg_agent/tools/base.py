"""Model-independent interface implemented by every registered tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from eeg_agent.domain import ReviewKind, ReviewStatus, ToolSpec
from eeg_agent.paradigms import (
    ParadigmConfig,
    ParadigmRegistry,
    apply_event_mapping,
)
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceManager


@dataclass(frozen=True, slots=True)
class ToolContext:
    run_id: str
    step_id: str
    repository: Repository
    workspace: WorkspaceManager


async def resolve_run_paradigm(
    context: ToolContext,
    registry: ParadigmRegistry,
) -> ParadigmConfig:
    """Resolve the reviewed, run-scoped paradigm without mutating its base config."""

    run = await context.repository.get_run(context.run_id)
    mapping = run.goal.constraints.event_mapping
    reviews = await context.repository.list_reviews(
        context.run_id,
        status=ReviewStatus.APPROVED,
    )
    for review in reversed(reviews):
        if review.kind is not ReviewKind.CONTINUOUS:
            continue
        execution_config = {**review.proposal, **review.config_overrides}
        reviewed_mapping = execution_config.get("event_mapping")
        if isinstance(reviewed_mapping, dict):
            mapping = {
                str(code): str(meaning)
                for code, meaning in reviewed_mapping.items()
            }
            break
    return apply_event_mapping(
        registry.get(run.goal.constraints.paradigm_id),
        mapping,
    )


class HarnessTool(Protocol):
    spec: ToolSpec
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        """Execute validated input inside the supplied run context."""
