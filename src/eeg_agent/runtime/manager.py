"""Per-run task locking, cancellation, and pause/resume coordination."""

from __future__ import annotations

import asyncio

from eeg_agent.domain import (
    Observation,
    ObservationStatus,
    PermissionDecision,
    PermissionRequest,
    PermissionScope,
    RunStatus,
    UserInputRequest,
)
from eeg_agent.storage import Repository, StateConflictError
from eeg_agent.workspace import WorkspaceManager

from .engine import RunEngine


class RunManager:
    def __init__(
        self,
        *,
        repository: Repository,
        workspace: WorkspaceManager,
        engine: RunEngine,
    ) -> None:
        self.repository = repository
        self.workspace = workspace
        self.engine = engine
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()

    async def start(self, run_id: str, *, max_steps: int | None = None) -> None:
        await self._launch(
            run_id,
            max_steps=max_steps,
            expected={RunStatus.CREATED, RunStatus.INTERRUPTED},
        )

    async def decide_permission(
        self,
        request_id: str,
        *,
        decision: PermissionDecision,
        scope: PermissionScope | None,
        feedback: str | None,
    ) -> PermissionRequest:
        request = await self.repository.get_permission(request_id)
        run = await self.repository.get_run(request.run_id)
        if run.status is not RunStatus.NEED_PERMISSION:
            raise StateConflictError(f"Run {run.run_id} is not waiting for permission")
        tool = self.engine.registry.get(request.tool_name)
        if tool is not None and tool.spec.always_confirm:
            scope = PermissionScope.ONCE
        decided = await self.repository.decide_permission(
            request_id,
            decision=decision,
            scope=scope,
            feedback=feedback,
        )
        await self._launch(
            run.run_id,
            max_steps=None,
            expected={RunStatus.NEED_PERMISSION},
        )
        return decided

    async def answer_user_input(self, request_id: str, answer: str) -> UserInputRequest:
        requests_run = await self._find_user_request_run(request_id)
        run = await self.repository.get_run(requests_run)
        if run.status is not RunStatus.NEED_USER_INPUT:
            raise StateConflictError(f"Run {run.run_id} is not waiting for user input")
        answered = await self.repository.answer_user_request(request_id, answer)
        await self.repository.update_step(
            answered.step_id,
            observation=Observation(
                status=ObservationStatus.SUCCESS,
                content={"answer_received": True},
            ),
        )
        await self._launch(
            run.run_id,
            max_steps=None,
            expected={RunStatus.NEED_USER_INPUT},
        )
        return answered

    async def cancel(self, run_id: str) -> None:
        async with self._lock:
            run = await self.repository.get_run(run_id)
            if run.status in {
                RunStatus.COMPLETED,
                RunStatus.FAILED,
                RunStatus.MAX_TURNS_REACHED,
                RunStatus.CANCELLED,
            }:
                raise StateConflictError(f"Run {run_id} is already terminal")
            await self.repository.set_run_status(
                run_id,
                RunStatus.CANCELLED,
                reason="user_cancelled",
            )
            task = self._tasks.get(run_id)
            if task and not task.done():
                task.cancel()

    async def shutdown(self) -> None:
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.engine.model.close()

    def is_active(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        return bool(task and not task.done())

    async def _launch(
        self,
        run_id: str,
        *,
        max_steps: int | None,
        expected: set[RunStatus],
    ) -> None:
        async with self._lock:
            active = self._tasks.get(run_id)
            if active and not active.done():
                raise StateConflictError(f"Run {run_id} already has an active task")
            self.workspace.ensure_run(run_id)
            await self.repository.set_run_status(
                run_id,
                RunStatus.QUEUED,
                reason="execution_queued",
                expected=expected,
            )
            task = asyncio.create_task(
                self.engine.run(run_id, max_steps=max_steps),
                name=f"eeg-agent-{run_id}",
            )
            self._tasks[run_id] = task

            def done_callback(completed: asyncio.Task[None]) -> None:
                self._consume_task(run_id, completed)

            task.add_done_callback(done_callback)

    def _consume_task(self, run_id: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(run_id) is task and task.done() and not task.cancelled():
            task.exception()

    async def _find_user_request_run(self, request_id: str) -> str:
        request = await self.repository.get_user_request(request_id)
        return request.run_id
