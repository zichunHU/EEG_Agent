"""Validated, bounded, observable tool execution."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from pydantic import ValidationError

from eeg_agent.domain import EventType, Observation, ObservationStatus

from .base import ToolContext
from .registry import ToolRegistry


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._logger = logging.getLogger(__name__)

    async def execute(
        self,
        tool_name: str,
        raw_input: dict[str, Any],
        context: ToolContext,
    ) -> Observation:
        tool = self.registry.get(tool_name)
        if tool is None:
            self._logger.error(
                "tool is not registered run_id=%s step_id=%s tool=%s input=%s",
                context.run_id,
                context.step_id,
                tool_name,
                json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
            )
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="unknown_tool",
                message=f"Tool is not registered: {tool_name}",
            )
            await context.repository.append_event(
                context.run_id,
                EventType.TOOL_FAILED,
                {"step_id": context.step_id, "tool_name": tool_name, "observation": observation},
            )
            return observation

        if tool.spec.required_skill:
            active_skills = await context.repository.list_active_skills(context.run_id)
            if tool.spec.required_skill not in active_skills:
                self._logger.error(
                    (
                        "tool required skill is inactive run_id=%s step_id=%s tool=%s "
                        "skill=%s input=%s"
                    ),
                    context.run_id,
                    context.step_id,
                    tool_name,
                    tool.spec.required_skill,
                    json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
                )
                observation = Observation(
                    status=ObservationStatus.ERROR,
                    error_code="skill_required",
                    message=(f"Tool {tool_name} requires active skill: {tool.spec.required_skill}"),
                )
                await context.repository.append_event(
                    context.run_id,
                    EventType.TOOL_FAILED,
                    {
                        "step_id": context.step_id,
                        "tool_name": tool_name,
                        "observation": observation,
                    },
                )
                return observation

        if tool.spec.required_successful_tool:
            steps = await context.repository.list_steps(context.run_id)
            prerequisite_succeeded = any(
                step.plan.tool_name == tool.spec.required_successful_tool
                and step.observation is not None
                and step.observation.status is ObservationStatus.SUCCESS
                for step in steps
            )
            if not prerequisite_succeeded:
                self._logger.error(
                    (
                        "tool prerequisite is missing run_id=%s step_id=%s tool=%s "
                        "required_successful_tool=%s input=%s"
                    ),
                    context.run_id,
                    context.step_id,
                    tool_name,
                    tool.spec.required_successful_tool,
                    json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
                )
                observation = Observation(
                    status=ObservationStatus.ERROR,
                    error_code="required_tool_missing",
                    message=(
                        f"Tool {tool_name} requires a successful "
                        f"{tool.spec.required_successful_tool} observation first"
                    ),
                )
                await context.repository.append_event(
                    context.run_id,
                    EventType.TOOL_FAILED,
                    {
                        "step_id": context.step_id,
                        "tool_name": tool_name,
                        "observation": observation,
                    },
                )
                return observation

        try:
            validated_input = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            self._logger.error(
                "invalid tool input run_id=%s step_id=%s tool=%s input=%s exception=%s",
                context.run_id,
                context.step_id,
                tool_name,
                json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
                exc,
            )
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="invalid_tool_input",
                message=str(exc),
            )
            await context.repository.append_event(
                context.run_id,
                EventType.TOOL_FAILED,
                {"step_id": context.step_id, "tool_name": tool_name, "observation": observation},
            )
            return observation

        await context.repository.append_event(
            context.run_id,
            EventType.TOOL_STARTED,
            {
                "step_id": context.step_id,
                "tool_name": tool_name,
                "tool_input": validated_input.model_dump(mode="json"),
            },
        )

        try:
            async with asyncio.timeout(tool.spec.timeout_seconds):
                raw_output = await tool.execute(validated_input, context)
            validated_output = tool.output_model.model_validate(raw_output)
            content = validated_output.model_dump(mode="json")
            observation = self._bounded_observation(content, tool.spec.max_result_size)
            await context.repository.append_event(
                context.run_id,
                EventType.TOOL_COMPLETED,
                {"step_id": context.step_id, "tool_name": tool_name, "observation": observation},
            )
            return observation
        except TimeoutError:
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="tool_timeout",
                message=f"Tool exceeded {tool.spec.timeout_seconds:g} seconds",
            )
        except (ValidationError, OSError, ValueError, RuntimeError) as exc:
            self._logger.exception(
                "tool execution failed run_id=%s step_id=%s tool=%s input=%s exception=%s",
                context.run_id,
                context.step_id,
                tool_name,
                json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
                exc,
            )
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="tool_execution_error",
                message=str(exc),
            )

        if observation.error_code == "tool_timeout":
            self._logger.error(
                "tool timed out run_id=%s step_id=%s tool=%s input=%s",
                context.run_id,
                context.step_id,
                tool_name,
                json.dumps(raw_input, ensure_ascii=False, sort_keys=True),
            )

        await context.repository.append_event(
            context.run_id,
            EventType.TOOL_FAILED,
            {"step_id": context.step_id, "tool_name": tool_name, "observation": observation},
        )
        return observation

    @staticmethod
    def _bounded_observation(content: dict[str, Any], limit: int) -> Observation:
        serialized = json.dumps(content, ensure_ascii=False, sort_keys=True)
        encoded = serialized.encode("utf-8")
        if len(encoded) <= limit:
            return Observation(
                status=ObservationStatus.SUCCESS,
                content=content,
                result_bytes=len(encoded),
            )
        preview = encoded[:limit].decode("utf-8", errors="ignore")
        return Observation(
            status=ObservationStatus.SUCCESS,
            content={"preview": preview, "original_bytes": len(encoded)},
            truncated=True,
            result_bytes=len(encoded),
        )
