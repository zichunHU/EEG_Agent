"""Strict permission decisions evaluated before every tool execution."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from eeg_agent.domain import (
    EventType,
    Observation,
    ObservationStatus,
    PermissionDecision,
    PermissionLevel,
    PermissionRequest,
    PermissionScope,
    PlannerDecision,
    RunRecord,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.storage import Repository
from eeg_agent.tools import HarnessTool


class PermissionCheckKind(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class PermissionCheck:
    kind: PermissionCheckKind
    request: PermissionRequest | None = None
    observation: Observation | None = None


def hash_tool_input(tool_input: dict[str, object]) -> str:
    canonical = json.dumps(
        tool_input,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class PermissionManager:
    def __init__(self, repository: Repository) -> None:
        self.repository = repository

    _logger = logging.getLogger(__name__)

    async def check(
        self,
        *,
        run: RunRecord,
        step_id: str,
        decision: PlannerDecision,
        tool: HarnessTool,
    ) -> PermissionCheck:
        level = tool.spec.permission_level
        if level is PermissionLevel.AUTO:
            return PermissionCheck(PermissionCheckKind.ALLOW)

        if tool.spec.required_successful_tool:
            expected_path = decision.tool_input.get("path")
            steps = await self.repository.list_steps(run.run_id)
            prerequisite_met = any(
                step.plan.tool_name == tool.spec.required_successful_tool
                and step.plan.tool_input.get("path") == expected_path
                and step.observation is not None
                and step.observation.status is ObservationStatus.SUCCESS
                for step in steps
            )
            if not prerequisite_met:
                return PermissionCheck(
                    PermissionCheckKind.DENY,
                    observation=Observation(
                        status=ObservationStatus.ERROR,
                        error_code="tool_prerequisite_required",
                        message=(
                            f"Tool {tool.spec.name} requires a successful "
                            f"{tool.spec.required_successful_tool} observation for this path"
                        ),
                    ),
                )

        if level is PermissionLevel.DENY:
            return PermissionCheck(
                PermissionCheckKind.DENY,
                observation=Observation(
                    status=ObservationStatus.DENIED,
                    error_code="permission_denied",
                    message=f"Tool is hard-denied by policy: {tool.spec.name}",
                ),
            )

        if _auto_permission_enabled(run):
            request = PermissionRequest(
                request_id=f"permission_{uuid4().hex}",
                run_id=run.run_id,
                step_id=step_id,
                tool_name=tool.spec.name,
                tool_input=decision.tool_input,
                input_hash=hash_tool_input(decision.tool_input),
                reason=decision.reasoning_summary,
                risk_level=decision.risk_level,
                created_at=utc_now(),
            )
            await self.repository.create_permission(request)
            await self.repository.decide_permission(
                request.request_id,
                decision=PermissionDecision.APPROVE,
                scope=PermissionScope.RUN,
                feedback="permission granted automatically (permission_mode=auto)",
            )
            await self.repository.append_event(
                run.run_id,
                EventType.PERMISSION_AUTO_GRANTED,
                {
                    "request_id": request.request_id,
                    "tool_name": tool.spec.name,
                    "message": "permission granted automatically",
                },
            )
            # The current engine invocation executes the approved call immediately;
            # marking it handled prevents a later resume from running it twice.
            await self.repository.mark_permission_processed(request.request_id)
            # Use warning level so this audit-relevant line remains visible with
            # Uvicorn's standard development logging configuration.
            self._logger.warning(
                "permission granted automatically run_id=%s tool=%s input=%s",
                run.run_id,
                tool.spec.name,
                json.dumps(decision.tool_input, ensure_ascii=False, sort_keys=True),
            )
            return PermissionCheck(PermissionCheckKind.ALLOW)

        has_grant = not tool.spec.always_confirm and (
            tool.spec.name in run.auto_allow_tools
            or await self.repository.has_tool_grant(run.run_id, tool.spec.name)
        )
        if has_grant and level in {PermissionLevel.CONFIGURABLE, PermissionLevel.CONFIRM}:
            return PermissionCheck(PermissionCheckKind.ALLOW)

        request = PermissionRequest(
            request_id=f"permission_{uuid4().hex}",
            run_id=run.run_id,
            step_id=step_id,
            tool_name=tool.spec.name,
            tool_input=decision.tool_input,
            input_hash=hash_tool_input(decision.tool_input),
            reason=decision.reasoning_summary,
            risk_level=decision.risk_level,
            created_at=utc_now(),
        )
        await self.repository.create_permission(request)
        return PermissionCheck(PermissionCheckKind.PENDING, request=request)


def _auto_permission_enabled(run: RunRecord) -> bool:
    """Return whether this persisted run explicitly chose user-facing auto approval."""

    return run.goal.constraints.get("permission_mode") == "auto"
