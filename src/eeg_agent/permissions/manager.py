"""Strict permission decisions evaluated before every tool execution."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from eeg_agent.domain import (
    Observation,
    ObservationStatus,
    PermissionLevel,
    PermissionRequest,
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

        has_grant = not tool.spec.always_confirm and (
            tool.spec.name in run.auto_allow_tools
            or await self.repository.has_tool_grant(run.run_id, tool.spec.name)
        )
        if has_grant and level in {PermissionLevel.CONFIGURABLE, PermissionLevel.CONFIRM}:
            return PermissionCheck(PermissionCheckKind.ALLOW)

        if level is PermissionLevel.DENY:
            return PermissionCheck(
                PermissionCheckKind.DENY,
                observation=Observation(
                    status=ObservationStatus.DENIED,
                    error_code="permission_denied",
                    message=f"Tool is hard-denied by policy: {tool.spec.name}",
                ),
            )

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
