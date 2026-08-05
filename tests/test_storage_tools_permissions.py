from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import cast

import pytest
from pydantic import BaseModel, ConfigDict

from eeg_agent.domain import (
    Artifact,
    DatasetStage,
    DatasetVersion,
    Observation,
    ObservationStatus,
    PermissionDecision,
    PermissionLevel,
    PermissionScope,
    PlanAction,
    PlannerDecision,
    ReviewDecisionInput,
    ReviewKind,
    ReviewRequest,
    ReviewStatus,
    RiskLevel,
    RunConstraints,
    RunGoal,
    RunRecord,
    RunStatus,
    ToolSpec,
    VisionConsent,
    VisualEvidenceRef,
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
    require_approved_review,
)
from eeg_agent.tools.matlab import MatlabRunner
from eeg_agent.tools.workbench import (
    RecommendAnalysisConfigInput,
    RecommendAnalysisConfigTool,
    RenderEegWindowTool,
    build_workbench_tools,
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


class PrerequisiteTool(ConfigurableTool):
    spec = ConfigurableTool.spec.model_copy(
        update={
            "name": "prerequisite_tool",
            "required_successful_tool": "inspect_exact_path",
        }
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
        RunGoal(goal="test", constraints=RunConstraints(paradigm_id="sub03-ui")),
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
    assert await repository.schema_version() == 4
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
async def test_schema_v4_migrates_legacy_grants_and_backfills_review_hash(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.db"
    repository = Repository(database)
    await repository.initialize()
    run = await make_run(repository)
    review = await repository.create_review(
        ReviewRequest(
            review_id="review_legacy",
            run_id=run.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash="a" * 64,
            proposal={"analysis_lowpass_hz": {"value": 30.0}},
            created_at=utc_now(),
        )
    )


    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE legacy_grants AS
                SELECT run_id, tool_name, created_at FROM run_grants;
            DROP TABLE run_grants;
            ALTER TABLE legacy_grants RENAME TO run_grants;

            CREATE TABLE legacy_reviews AS
                SELECT review_id, run_id, kind, proposal_hash, parent_version_id,
                       proposal_json, candidate_ids_json, status,
                       selected_candidate_ids_json, config_overrides_json, feedback,
                       created_by_step, created_at, decided_at
                FROM reviews;
            DROP TABLE reviews;
            ALTER TABLE legacy_reviews RENAME TO reviews;
            """
        )
    await repository.initialize()
    migrated = await repository.get_review(review.review_id)
    assert await repository.schema_version() == 4
    assert len(migrated.execution_config_hash) == 64
    assert not await repository.has_tool_grant(run.run_id, "legacy", "0" * 64)


@pytest.mark.asyncio
async def test_dataset_review_and_visual_gate_lifecycle(
    repository: Repository, tmp_path: Path
) -> None:
    run = await make_run(repository)
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    version = DatasetVersion(
        version_id="version_one",
        run_id=run.run_id,
        stage=DatasetStage.INSPECTED,
        profile_name="generic",
        config_hash="a" * 64,
        source_hashes={"uploads/a.set": "b" * 64},
        created_at=utc_now(),
    )
    assert await repository.add_dataset_version(version) == version
    assert await repository.get_dataset_version(version.version_id) == version
    assert await repository.list_dataset_versions(run.run_id) == [version]
    with pytest.raises(NotFoundError):
        await repository.get_dataset_version("missing")

    review = ReviewRequest(
        review_id="review_one",
        run_id=run.run_id,
        kind=ReviewKind.ICA,
        proposal_hash="c" * 64,
        parent_version_id=version.version_id,
        proposal={"remove": ["ic_1"]},
        candidate_ids=["ic_1"],
        created_at=utc_now(),
    )
    await repository.create_review(review)
    assert await repository.get_review(review.review_id) == review
    assert await repository.list_reviews(run.run_id, status=ReviewStatus.PENDING) == [review]
    pending_context = ToolContext(
        run_id=run.run_id,
        step_id="step_pending",
        repository=repository,
        workspace=workspace,
    )
    with pytest.raises(WorkspaceError, match="not been approved"):
        await require_approved_review(
            pending_context,
            review_id=review.review_id,
            proposal_hash=review.proposal_hash,
            parent_version_id=version.version_id,
            kind=ReviewKind.ICA,
        )
    with pytest.raises(StateConflictError, match="changed"):
        await repository.decide_review(
            review.review_id,
            ReviewDecisionInput(decision="approve", proposal_hash="d" * 64),
        )
    with pytest.raises(StateConflictError, match="unknown"):
        await repository.decide_review(
            review.review_id,
            ReviewDecisionInput(
                decision="approve",
                proposal_hash=review.proposal_hash,
                selected_candidate_ids=["ic_9"],
            ),
        )
    approved = await repository.decide_review(
        review.review_id,
        ReviewDecisionInput(
            decision="approve",
            proposal_hash=review.proposal_hash,
            selected_candidate_ids=["ic_1"],
        ),
    )
    assert approved.status is ReviewStatus.APPROVED
    context = ToolContext(
        run_id=run.run_id,
        step_id="step_test",
        repository=repository,
        workspace=workspace,
    )
    assert (
        await require_approved_review(
            context,
            review_id=review.review_id,
            proposal_hash=review.proposal_hash,
            parent_version_id=version.version_id,
            kind=ReviewKind.ICA,
        )
    ).selected_candidate_ids == ["ic_1"]
    with pytest.raises(WorkspaceError, match="stale"):
        await require_approved_review(
            context,
            review_id=review.review_id,
            proposal_hash="e" * 64,
            parent_version_id=version.version_id,
            kind=ReviewKind.ICA,
        )
    with pytest.raises(WorkspaceError, match="run and stage"):
        await require_approved_review(
            context,
            review_id=review.review_id,
            proposal_hash=review.proposal_hash,
            parent_version_id=version.version_id,
            kind=ReviewKind.EPOCH,
        )
    with pytest.raises(WorkspaceError, match="different parent"):
        await require_approved_review(
            context,
            review_id=review.review_id,
            proposal_hash=review.proposal_hash,
            parent_version_id=None,
            kind=ReviewKind.ICA,
        )

    visual = VisualEvidenceRef(
        visual_id="visual_one",
        run_id=run.run_id,
        source_kind="artifact",
        source_id="artifact_one",
        relative_path="artifacts/qc.png",
        sha256="f" * 64,
        media_type="image/png",
        description="QC",
        created_at=utc_now(),
    )
    await repository.add_visual_evidence(visual)
    selected = await repository.select_visual_evidence(run.run_id, [visual.visual_id])
    assert selected[0].selected
    with pytest.raises(StateConflictError):
        await repository.select_visual_evidence(run.run_id, ["x"] * 5)
    consent = VisionConsent(
        run_id=run.run_id,
        profile_id="profile_one",
        source_kinds={"artifact"},
        granted_at=utc_now(),
    )
    assert await repository.grant_vision_consent(consent) == consent
    assert await repository.get_vision_consent(run.run_id) == consent


@pytest.mark.asyncio
async def test_review_rejects_unknown_override_and_detects_execution_hash_tampering(
    repository: Repository,
    tmp_path: Path,
) -> None:
    run = await make_run(repository)
    review = await repository.create_review(
        ReviewRequest(
            review_id="review_execution_hash",
            run_id=run.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash="d" * 64,
            proposal={"analysis_lowpass_hz": {"value": 30.0}},
            created_at=utc_now(),
        )
    )
    with pytest.raises(StateConflictError, match="unsupported"):
        await repository.decide_review(
            review.review_id,
            ReviewDecisionInput(
                decision="approve",
                proposal_hash=review.proposal_hash,
                config_overrides={"unreviewed_parameter": 99},
            ),
        )
    approved = await repository.decide_review(
        review.review_id,
        ReviewDecisionInput(
            decision="approve",
            proposal_hash=review.proposal_hash,
            config_overrides={"analysis_lowpass_hz": 40.0},
        ),
    )
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE reviews SET execution_config_hash = ? WHERE review_id = ?",
            ("0" * 64, review.review_id),
        )
    workspace = WorkspaceManager(tmp_path / "review-runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(run.run_id, "step_review_hash", repository, workspace)
    with pytest.raises(WorkspaceError, match="execution configuration hash"):
        await require_approved_review(
            context,
            review_id=approved.review_id,
            proposal_hash=approved.proposal_hash,
            parent_version_id=None,
            kind=ReviewKind.CONTINUOUS,
        )


@pytest.mark.asyncio
async def test_recommendation_is_data_driven_and_creates_review(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await make_run(repository)
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(
        run_id=run.run_id,
        step_id="step_recommend",
        repository=repository,
        workspace=workspace,
    )
    tool = RecommendAnalysisConfigTool()

    async def inspection(_context: ToolContext, _path: str) -> dict[str, object]:
        return {
            "sampling_rate": 100.0,
            "channel_location_status": "missing",
            "reference": "Cz",
            "event_types": ["S  1", "S  2"],
        }

    monkeypatch.setattr(tool, "_inspection", inspection)
    result = await tool.execute(
        RecommendAnalysisConfigInput(
            path="uploads/sample.vhdr",
            analysis_goal="ERP and alpha",
        ),
        context,
    )
    payload = result.model_dump(mode="json")
    assert payload["configuration"]["analysis_lowpass_hz"]["value"] == 30.0
    assert payload["configuration"]["reference"]["value"] == "keep_existing"
    assert "不匹配" in payload["configuration"]["unresolved_requirements"][0]
    assert payload["review"]["status"] == "pending"
    assert workspace.resolve_relative(run.run_id, payload["artifact_path"]).is_file()

    inspection_step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="inspect",
            action=PlanAction.TOOL,
            tool_name="inspect_eeg_bundle",
            tool_input={"path": "uploads/observed.set"},
            risk_level=RiskLevel.LOW,
        ),
    )
    await repository.update_step(
        inspection_step.step_id,
        observation=Observation(
            status=ObservationStatus.SUCCESS,
            content={"sampling_rate": 250.0},
        ),
    )
    observed = await RecommendAnalysisConfigTool._inspection(context, "uploads/observed.set")
    assert observed["sampling_rate"] == 250.0
    with pytest.raises(WorkspaceError, match="successful inspection"):
        await RecommendAnalysisConfigTool._inspection(context, "uploads/missing.set")

    proposal_tool = next(
        item
        for item in build_workbench_tools(cast(MatlabRunner, object()))
        if item.spec.name == "fit_ica"
    )
    assert proposal_tool.spec.name == "fit_ica"
    assert proposal_tool.spec.permission_level is PermissionLevel.CONFIRM
    assert RecommendAnalysisConfigTool.spec.timeout_seconds == 300
    assert {"analysis_path", "ica_path", "parent_version_id"} <= set(
        proposal_tool.spec.input_schema["required"]
    )

    from types import SimpleNamespace

    import numpy as np

    import eeg_agent.tools.workbench as workbench

    source = workspace.resolve_relative(run.run_id, "uploads/sample.set")
    source.write_bytes(b"fixture")

    def fake_info(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(channel_names=["Fz", "Cz"])

    def fake_window(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(
            data=np.array([[0.0, 1e-6, -1e-6], [0.0, 0.0, 0.0]]),
            channel_names=["Fz", "Cz"],
            sampling_rate=100.0,
        )

    monkeypatch.setattr(workbench, "read_eeg_info", fake_info)
    monkeypatch.setattr(workbench, "read_eeg_window", fake_window)
    rendered = await RenderEegWindowTool().execute(
        workbench.RenderEegWindowInput(path="uploads/sample.set", end_seconds=1),
        context,
    )
    assert rendered.displayed_points == 3
    assert (await repository.list_visual_evidence(run.run_id))[-1].media_type == "image/png"
    with pytest.raises(WorkspaceError, match="greater"):
        await RenderEegWindowTool().execute(
            workbench.RenderEegWindowInput(
                path="uploads/sample.set", start_seconds=2, end_seconds=1
            ),
            context,
        )
    with pytest.raises(WorkspaceError, match="30 seconds"):
        await RenderEegWindowTool().execute(
            workbench.RenderEegWindowInput(path="uploads/sample.set", end_seconds=31),
            context,
        )

    plot = workspace.artifact_path(run.run_id, "window_test.png")
    RenderEegWindowTool._plot(
        plot,
        np.array([[0.0, 1e-6, -1e-6], [0.0, 0.0, 0.0]]),
        ["Fz", "Cz"],
        100.0,
        1,
    )
    assert plot.is_file()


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
    assert await repository.has_tool_grant(
        run.run_id,
        configurable.spec.name,
        hash_tool_input({}),
    )
    allowed = await manager.check(
        run=await repository.get_run(run.run_id),
        step_id=step.step_id,
        decision=step.plan,
        tool=configurable,
    )
    assert allowed.kind is PermissionCheckKind.ALLOW

    changed_decision = plan("configurable_tool").model_copy(
        update={"tool_input": {"variant": "different-scientific-input"}}
    )
    changed_step = await repository.create_step(run.run_id, changed_decision)
    changed = await manager.check(
        run=await repository.get_run(run.run_id),
        step_id=changed_step.step_id,
        decision=changed_decision,
        tool=configurable,
    )
    assert changed.kind is PermissionCheckKind.PENDING
    assert changed.request is not None
    assert changed.request.input_hash != check.request.input_hash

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
async def test_explicit_auto_permission_mode_records_audited_grant(
    repository: Repository,
) -> None:
    run = await repository.create_run(
        RunGoal(
            goal="explicit auto policy",
            constraints=RunConstraints(
                paradigm_id="p300-oddball",
                permission_mode="auto",
            ),
        ),
        max_turns=5,
        auto_allow_tools=set(),
    )
    decision = plan("configurable_tool")
    step = await repository.create_step(run.run_id, decision)
    checked = await PermissionManager(repository).check(
        run=run,
        step_id=step.step_id,
        decision=decision,
        tool=ConfigurableTool(),
    )
    assert checked.kind is PermissionCheckKind.ALLOW
    permissions = await repository.get_unprocessed_permission(run.run_id)
    assert permissions is None
    events = await repository.list_events(run.run_id)
    assert any(event.event_type.value == "permission.auto_granted" for event in events)


@pytest.mark.asyncio
async def test_permission_requires_successful_prerequisite_for_exact_path(
    repository: Repository,
) -> None:
    run = await make_run(repository)
    target = plan("prerequisite_tool").model_copy(
        update={"tool_input": {"path": "uploads/target.set"}}
    )
    target_step = await repository.create_step(run.run_id, target)
    manager = PermissionManager(repository)
    denied = await manager.check(
        run=run,
        step_id=target_step.step_id,
        decision=target,
        tool=PrerequisiteTool(),
    )
    assert denied.kind is PermissionCheckKind.DENY
    assert denied.observation is not None
    assert denied.observation.error_code == "tool_prerequisite_required"

    prerequisite = plan("inspect_exact_path").model_copy(
        update={"tool_input": {"path": "uploads/target.set"}}
    )
    prerequisite_step = await repository.create_step(run.run_id, prerequisite)
    await repository.update_step(
        prerequisite_step.step_id,
        observation=Observation(status=ObservationStatus.SUCCESS, content={"ok": True}),
    )
    pending = await manager.check(
        run=run,
        step_id=target_step.step_id,
        decision=target,
        tool=PrerequisiteTool(),
    )
    assert pending.kind is PermissionCheckKind.PENDING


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
