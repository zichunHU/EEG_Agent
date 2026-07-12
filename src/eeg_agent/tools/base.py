"""Model-independent interface implemented by every registered tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from eeg_agent.domain import ToolSpec
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceManager


@dataclass(frozen=True, slots=True)
class ToolContext:
    run_id: str
    step_id: str
    repository: Repository
    workspace: WorkspaceManager


class HarnessTool(Protocol):
    spec: ToolSpec
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        """Execute validated input inside the supplied run context."""
