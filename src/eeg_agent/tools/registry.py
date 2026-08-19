"""Tool registry enforcing unique, discoverable names."""

from __future__ import annotations

from collections.abc import Iterable

from eeg_agent.domain import ToolSpec

from .base import HarnessTool


class DuplicateToolError(ValueError):
    pass


class ToolRegistry:
    def __init__(self, tools: Iterable[HarnessTool] = ()) -> None:
        self._tools: dict[str, HarnessTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: HarnessTool) -> None:
        name = tool.spec.name
        if name in self._tools:
            raise DuplicateToolError(f"Tool already registered: {name}")
        self._tools[name] = tool

    def unregister(self, name: str) -> HarnessTool | None:
        """Remove a tool from discovery/execution and return the prior instance."""

        return self._tools.pop(name, None)

    def get(self, name: str) -> HarnessTool | None:
        return self._tools.get(name)

    def require(self, name: str) -> HarnessTool:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name}")
        return tool

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]
