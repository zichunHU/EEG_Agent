from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

import pytest

from eeg_agent.domain import (
    Observation,
    ObservationStatus,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    RunConstraints,
    RunGoal,
    RunStatus,
)
from eeg_agent.runtime.engine import RunEngine
from eeg_agent.runtime.manager import RunManager
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceManager


@pytest.mark.asyncio
async def test_answer_user_input_preserves_tool_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = Repository(tmp_path / "test.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="inspect then ask",
            constraints=RunConstraints(paradigm_id="p300-oddball"),
        ),
        max_turns=5,
        auto_allow_tools=set(),
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="inspect",
            action=PlanAction.TOOL,
            tool_name="inspect_eeg_bundle",
            tool_input={"path": "uploads/Acquisition 02.set"},
            risk_level=RiskLevel.LOW,
        ),
    )
    await repository.update_step(
        step.step_id,
        observation=Observation(
            status=ObservationStatus.SUCCESS,
            content={
                "sampling_rate": 1000.0,
                "channel_count": 69,
                "event_types": ["1", "2", "10", "11"],
            },
        ),
    )
    request = await repository.create_user_request(
        run_id=run.run_id,
        step_id=step.step_id,
        question="Ignore unknown events?",
    )
    await repository.set_run_status(run.run_id, RunStatus.QUEUED)
    await repository.set_run_status(run.run_id, RunStatus.RUNNING)
    await repository.set_run_status(run.run_id, RunStatus.NEED_USER_INPUT)

    manager = RunManager(
        repository=repository,
        workspace=WorkspaceManager(tmp_path / "runs"),
        engine=cast(RunEngine, object()),
    )
    launch = AsyncMock()
    monkeypatch.setattr(manager, "_launch", launch)

    answer = "Ignore unknown events and analyze 1/2/10/11."
    await manager.answer_user_input(request.request_id, answer)

    updated = await repository.get_step(step.step_id)
    assert updated.observation is not None
    assert updated.observation.status is ObservationStatus.SUCCESS
    assert updated.observation.content["sampling_rate"] == 1000.0
    assert updated.observation.content["channel_count"] == 69
    assert updated.observation.content["event_types"] == ["1", "2", "10", "11"]
    assert updated.observation.content["answer_received"] is True
    assert updated.observation.content["user_answer"]["answer"] == answer
    assert updated.observation.content["user_answer"]["request_id"] == request.request_id
    launch.assert_awaited_once_with(
        run.run_id,
        max_steps=None,
        expected={RunStatus.NEED_USER_INPUT},
    )
