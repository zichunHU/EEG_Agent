from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from eeg_agent.domain import (
    Artifact,
    ObservationStatus,
    PermissionDecision,
    PermissionLevel,
    PermissionScope,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    RunGoal,
    RunRecord,
    RunStatus,
    ToolSpec,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.permissions import PermissionCheckKind, PermissionManager, hash_tool_input
from eeg_agent.storage import NotFoundError, Repository, StateConflictError
from eeg_agent.tools import (
    DuplicateToolError,
    ListWorkspaceTool,
    ReadFileTool,
    ToolContext,
    ToolExecutor,
    ToolRegistry,
    WriteArtifactTool,
)
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


class EmptyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LargeOutput(BaseModel):
    value: str


class ConfigurableTool:
    input_model: type[BaseModel] = EmptyModel
    output_model: type[BaseModel] = EmptyModel
    spec = ToolSpec(
        name="configurable_tool",
        description="configurable",
        input_schema=EmptyModel.model_json_schema(),
        output_schema=EmptyModel.model_json_schema(),
        permission_level=PermissionLevel.CONFIGURABLE,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        del tool_input, context
        return EmptyModel()


class DeniedTool(ConfigurableTool):
    spec = ConfigurableTool.spec.model_copy(
        update={"name": "denied_tool", "permission_level": PermissionLevel.DENY}
    )


class AlwaysConfirmTool(ConfigurableTool):
    spec = ConfigurableTool.spec.model_copy(
        update={"name": "always_confirm_tool", "always_confirm": True}
    )


class LargeTool(ConfigurableTool):
    output_model: type[BaseModel] = LargeOutput
    spec = ToolSpec(
        name="large_tool",
        description="large",
        input_schema=EmptyModel.model_json_schema(),
        output_schema=LargeOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
        max_result_size=20,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        del tool_input, context
        return LargeOutput(value="x" * 100)


class SlowTool(ConfigurableTool):
    spec = ToolSpec(
        name="slow_tool",
        description="slow",
        input_schema=EmptyModel.model_json_schema(),
        output_schema=EmptyModel.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
        timeout_seconds=0.001,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        del tool_input, context
        await asyncio.sleep(0.02)
        return EmptyModel()


class ErrorTool(ConfigurableTool):
    spec = ToolSpec(
        name="error_tool",
        description="error",
        input_schema=EmptyModel.model_json_schema(),
        output_schema=EmptyModel.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        del tool_input, context
        raise ValueError("intentional tool error")


@pytest.fixture
async def repository(tmp_path: Path) -> Repository:
    repo = Repository(tmp_path / "test.db")
    await repo.initialize()
    return repo


async def make_run(repository: Repository, auto_allow_tools: set[str] | None = None) -> RunRecord:
    return await repository.create_run(
        RunGoal(goal="test"),
        max_turns=20,
        auto_allow_tools=auto_allow_tools or set(),
    )


def plan(tool_name: str) -> PlannerDecision:
    return PlannerDecision(
        reasoning_summary="test permission",
        action=PlanAction.TOOL,
        tool_name=tool_name,
        tool_input={},
        risk_level=RiskLevel.MEDIUM,
    )


@pytest.mark.asyncio
async def test_repository_lifecycle_and_restart(repository: Repository) -> None:
    run = await make_run(repository)
    assert await repository.schema_version() == 2
    await repository.set_run_status(run.run_id, RunStatus.QUEUED)
    await repository.set_run_status(run.run_id, RunStatus.RUNNING)
    assert await repository.mark_active_runs_interrupted() == 1
    interrupted = await repository.get_run(run.run_id)
    assert interrupted.status is RunStatus.INTERRUPTED
    assert interrupted.error == "service_restart"
    events = await repository.list_events(run.run_id)
    assert events[-1].payload["reason"] == "service_restart"
    assert await repository.mark_active_runs_interrupted() == 0
    with pytest.raises(NotFoundError):
        await repository.get_run("run_missing")
    with pytest.raises(StateConflictError):
        await repository.set_run_status(
            run.run_id,
            RunStatus.RUNNING,
            expected={RunStatus.CREATED},
        )


@pytest.mark.asyncio
async def test_artifact_bundle_registration_is_atomic(repository: Repository) -> None:
    run = await make_run(repository)
    first = Artifact(
        artifact_id="artifact_first",
        run_id=run.run_id,
        artifact_type="json",
        relative_path="artifacts/duplicate.json",
        created_by_step="step_test",
        description="first",
        size_bytes=1,
        sha256="a" * 64,
        created_at=utc_now(),
    )
    duplicate = first.model_copy(update={"artifact_id": "artifact_second"})

    with pytest.raises(StateConflictError, match="Artifact already exists"):
        await repository.add_artifacts([first, duplicate])

    assert await repository.list_artifacts(run.run_id) == []


@pytest.mark.asyncio
async def test_permission_levels_and_run_grant(repository: Repository) -> None:
    run = await make_run(repository)
    step = await repository.create_step(run.run_id, plan("configurable_tool"))
    manager = PermissionManager(repository)
    configurable = ConfigurableTool()
    check = await manager.check(
        run=run,
        step_id=step.step_id,
        decision=step.plan,
        tool=configurable,
    )
    assert check.kind is PermissionCheckKind.PENDING
    assert check.request is not None
    assert check.request.input_hash == hash_tool_input({})

    decided = await repository.decide_permission(
        check.request.request_id,
        decision=PermissionDecision.APPROVE,
        scope=PermissionScope.RUN,
        feedback=None,
    )
    assert decided.status.value == "approved"
    assert await repository.has_tool_grant(run.run_id, configurable.spec.name)
    allowed = await manager.check(
        run=await repository.get_run(run.run_id),
        step_id=step.step_id,
        decision=step.plan,
        tool=configurable,
    )
    assert allowed.kind is PermissionCheckKind.ALLOW

    denied = DeniedTool()
    denied_step = await repository.create_step(run.run_id, plan("denied_tool"))
    deny_check = await manager.check(
        run=run,
        step_id=denied_step.step_id,
        decision=denied_step.plan,
        tool=denied,
    )
    assert deny_check.kind is PermissionCheckKind.DENY
    assert deny_check.observation is not None


@pytest.mark.asyncio
async def test_always_confirm_tool_cannot_inherit_run_grants(repository: Repository) -> None:
    run = await make_run(repository, {"always_confirm_tool"})
    step = await repository.create_step(run.run_id, plan("always_confirm_tool"))
    manager = PermissionManager(repository)
    tool = AlwaysConfirmTool()

    first = await manager.check(
        run=run,
        step_id=step.step_id,
        decision=step.plan,
        tool=tool,
    )
    assert first.kind is PermissionCheckKind.PENDING
    assert first.request is not None
    await repository.decide_permission(
        first.request.request_id,
        decision=PermissionDecision.APPROVE,
        scope=PermissionScope.RUN,
        feedback=None,
    )

    second = await manager.check(
        run=await repository.get_run(run.run_id),
        step_id=step.step_id,
        decision=step.plan,
        tool=tool,
    )
    assert second.kind is PermissionCheckKind.PENDING


@pytest.mark.asyncio
async def test_permission_conflicts(repository: Repository) -> None:
    run = await make_run(repository)
    step = await repository.create_step(run.run_id, plan("configurable_tool"))
    manager = PermissionManager(repository)
    check = await manager.check(
        run=run,
        step_id=step.step_id,
        decision=step.plan,
        tool=ConfigurableTool(),
    )
    assert check.request
    await repository.decide_permission(
        check.request.request_id,
        decision=PermissionDecision.REJECT,
        scope=None,
        feedback="no",
    )
    with pytest.raises(StateConflictError):
        await repository.decide_permission(
            check.request.request_id,
            decision=PermissionDecision.REJECT,
            scope=None,
            feedback=None,
        )
    assert await repository.get_unprocessed_permission(run.run_id)
    await repository.mark_permission_processed(check.request.request_id)
    assert await repository.get_unprocessed_permission(run.run_id) is None


@pytest.mark.asyncio
async def test_registry_executor_limits_and_timeout(repository: Repository, tmp_path: Path) -> None:
    with pytest.raises(DuplicateToolError):
        ToolRegistry([ListWorkspaceTool(), ListWorkspaceTool()])
    registry = ToolRegistry([LargeTool(), SlowTool(), ErrorTool()])
    executor = ToolExecutor(registry)
    run = await make_run(repository)
    context = ToolContext(
        run_id=run.run_id,
        step_id="step_test",
        repository=repository,
        workspace=WorkspaceManager(tmp_path / "runs"),
    )
    unknown = await executor.execute("missing", {}, context)
    assert unknown.error_code == "unknown_tool"
    invalid = await executor.execute("large_tool", {"extra": True}, context)
    assert invalid.error_code == "invalid_tool_input"
    large = await executor.execute("large_tool", {}, context)
    assert large.status is ObservationStatus.SUCCESS
    assert large.truncated
    timed_out = await executor.execute("slow_tool", {}, context)
    assert timed_out.error_code == "tool_timeout"
    failed = await executor.execute("error_tool", {}, context)
    assert failed.error_code == "tool_execution_error"
    assert registry.require("large_tool").spec.name == "large_tool"
    with pytest.raises(KeyError):
        registry.require("missing")


@pytest.mark.asyncio
async def test_workspace_and_builtin_artifact(repository: Repository, tmp_path: Path) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run = await make_run(repository)
    workspace.ensure_run(run.run_id)
    with pytest.raises(WorkspaceError):
        workspace.upload_path(run.run_id, "../evil.txt")
    with pytest.raises(WorkspaceError):
        workspace.artifact_path(run.run_id, "report.pdf")
    with pytest.raises(WorkspaceError):
        workspace.resolve_relative(run.run_id, "../../outside.txt")

    step = await repository.create_step(run.run_id, plan("write_artifact"))
    tool = WriteArtifactTool()
    output = await tool.execute(
        tool.input_model.model_validate(
            {"name": "report.md", "content": "hello", "description": "report"}
        ),
        ToolContext(run.run_id, step.step_id, repository, workspace),
    )
    assert output.model_dump()["size_bytes"] == 5
    assert len(await repository.list_artifacts(run.run_id)) == 1
    with pytest.raises(WorkspaceError, match="already exists"):
        await tool.execute(
            tool.input_model.model_validate({"name": "report.md", "content": "again"}),
            ToolContext(run.run_id, step.step_id, repository, workspace),
        )


@pytest.mark.asyncio
async def test_read_file_tool(repository: Repository, tmp_path: Path) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run = await make_run(repository)
    workspace.ensure_run(run.run_id)
    text_path = workspace.upload_path(run.run_id, "notes.txt")
    text_path.write_text("hello EEG", encoding="utf-8")
    step = await repository.create_step(run.run_id, plan("read_file"))
    tool = ReadFileTool()
    context = ToolContext(run.run_id, step.step_id, repository, workspace)
    output = await tool.execute(
        tool.input_model.model_validate({"path": "uploads/notes.txt"}), context
    )
    assert output.model_dump()["content"] == "hello EEG"
    with pytest.raises(WorkspaceError, match="does not exist"):
        await tool.execute(
            tool.input_model.model_validate({"path": "uploads/missing.txt"}), context
        )
    binary_path = workspace.upload_path(run.run_id, "data.pdf")
    binary_path.write_bytes(b"pdf")
    with pytest.raises(WorkspaceError, match="text format"):
        await tool.execute(tool.input_model.model_validate({"path": "uploads/data.pdf"}), context)
