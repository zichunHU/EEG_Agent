"""Planner-permission-tool-observation-verifier autonomous loop."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from pathlib import Path

from pydantic import ValidationError

from eeg_agent.canonical import canonical_hash
from eeg_agent.domain import (
    TERMINAL_RUN_STATUSES,
    AgentStep,
    EventType,
    Observation,
    ObservationStatus,
    PermissionStatus,
    PlanAction,
    PlannerDecision,
    RunStatus,
    VerificationDecision,
    VerificationStatus,
)
from eeg_agent.models import ModelClient, ModelContext
from eeg_agent.paradigms import ParadigmRegistry, default_paradigm_registry
from eeg_agent.permissions import (
    PermissionCheckKind,
    PermissionManager,
    hash_tool_input,
)
from eeg_agent.skills import SkillRegistry
from eeg_agent.storage import Repository
from eeg_agent.tools import HarnessTool, ToolContext, ToolExecutor, ToolRegistry
from eeg_agent.workspace import WorkspaceManager


class RunEngine:
    """Executes one run until a pause, terminal state, or requested step boundary."""

    def __init__(
        self,
        *,
        repository: Repository,
        workspace: WorkspaceManager,
        registry: ToolRegistry,
        executor: ToolExecutor,
        permissions: PermissionManager,
        model: ModelClient,
        skills: SkillRegistry,
        paradigms: ParadigmRegistry | None = None,
    ) -> None:
        self.repository = repository
        self.workspace = workspace
        self.registry = registry
        self.executor = executor
        self.permissions = permissions
        self.model = model
        self.skills = skills
        self.paradigms = paradigms or default_paradigm_registry()
        self._logger = logging.getLogger(__name__)

    async def run(self, run_id: str, *, max_steps: int | None = None) -> None:
        processed_steps = 0
        try:
            await self.repository.set_run_status(
                run_id,
                RunStatus.RUNNING,
                expected={RunStatus.QUEUED},
            )

            pending_permission = await self.repository.get_unprocessed_permission(run_id)
            if pending_permission:
                should_continue = await self._resume_permission(pending_permission.request_id)
                processed_steps += 1
                if not should_continue:
                    return

            while True:
                run = await self.repository.get_run(run_id)
                if run.status in TERMINAL_RUN_STATUSES:
                    return
                if run.turn_count >= run.max_turns:
                    await self.repository.set_run_status(
                        run_id,
                        RunStatus.MAX_TURNS_REACHED,
                        reason="max_turns_reached",
                        error="Maximum planner turns reached",
                    )
                    return
                if max_steps is not None and processed_steps >= max_steps:
                    await self.repository.set_run_status(
                        run_id,
                        RunStatus.INTERRUPTED,
                        reason="step_limit_reached",
                    )
                    return

                context = await self._model_context(run_id)
                await self._record_model_invocation(
                    run_id,
                    self._planner_phase(context),
                )
                decision = await self.model.plan(context)
                self._logger.info(
                    "planner decision run_id=%s action=%s skill=%s tool=%s input=%s",
                    run_id,
                    decision.action,
                    decision.skill_name,
                    decision.tool_name,
                    json.dumps(decision.tool_input, ensure_ascii=False, sort_keys=True),
                )
                step = await self.repository.create_step(run_id, decision)
                processed_steps += 1

                if decision.action is PlanAction.ACTIVATE_SKILL:
                    should_continue = await self._activate_skill(step)
                    if not should_continue:
                        return
                    continue

                if decision.action is PlanAction.ASK_USER:
                    await self._ask_user(step, decision.question or "请补充信息。")
                    return

                if decision.action is PlanAction.FINISH:
                    should_continue = await self._verify_and_route(step, None)
                    if not should_continue:
                        return
                    continue

                should_continue = await self._execute_planned_tool(step)
                if not should_continue:
                    return
        except asyncio.CancelledError:
            run = await self.repository.get_run(run_id)
            if run.status is not RunStatus.CANCELLED:
                await self.repository.set_run_status(
                    run_id,
                    RunStatus.INTERRUPTED,
                    reason="task_cancelled",
                )
            raise
        except Exception as exc:
            self._logger.exception("run failed run_id=%s exception=%s", run_id, exc)
            run = await self.repository.get_run(run_id)
            if run.status not in TERMINAL_RUN_STATUSES:
                await self.repository.set_run_status(
                    run_id,
                    RunStatus.FAILED,
                    reason="unhandled_runtime_error",
                    error=f"{type(exc).__name__}: {exc}",
                )

    async def _execute_planned_tool(self, step: AgentStep) -> bool:
        tool_name = step.plan.tool_name or ""
        tool = self.registry.get(tool_name)
        if tool is None:
            self._logger.error(
                "planner selected unknown tool run_id=%s step_id=%s tool=%s input=%s",
                step.run_id,
                step.step_id,
                tool_name,
                json.dumps(step.plan.tool_input, ensure_ascii=False, sort_keys=True),
            )
            observation = await self.executor.execute(
                tool_name,
                step.plan.tool_input,
                self._tool_context(step),
            )
            return await self._verify_and_route(step, observation)

        run = await self.repository.get_run(step.run_id)
        permission_decision = self._permission_decision(tool, step.plan)
        permission = await self.permissions.check(
            run=run,
            step_id=step.step_id,
            decision=permission_decision,
            tool=tool,
        )
        if permission.kind is PermissionCheckKind.PENDING:
            await self.repository.set_run_status(
                step.run_id,
                RunStatus.NEED_PERMISSION,
                reason=permission.request.request_id if permission.request else None,
            )
            return False
        if permission.kind is PermissionCheckKind.DENY:
            return await self._verify_and_route(
                step,
                permission.observation
                or Observation(
                    status=ObservationStatus.DENIED,
                    error_code="permission_denied",
                    message="Tool denied by policy",
                ),
            )

        observation = await self.executor.execute(
            tool_name,
            step.plan.tool_input,
            self._tool_context(step),
        )
        return await self._verify_and_route(step, observation)

    async def _activate_skill(self, step: AgentStep) -> bool:
        name = step.plan.skill_name or ""
        try:
            skill = self.skills.activate(name)
            await self.repository.activate_skill(step.run_id, name)
            await self.repository.append_event(
                step.run_id,
                EventType.SKILL_ACTIVATED,
                {"step_id": step.step_id, "skill_name": name},
            )
            observation = Observation(
                status=ObservationStatus.SUCCESS,
                content={
                    "name": skill.name,
                    "description": skill.description,
                    "allowed_tools": skill.allowed_tools,
                },
            )
        except KeyError as exc:
            self._logger.error(
                "planner selected unknown skill run_id=%s step_id=%s skill=%s exception=%s",
                step.run_id,
                step.step_id,
                name,
                exc,
            )
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="unknown_skill",
                message=str(exc),
            )
        return await self._verify_and_route(step, observation)

    async def _resume_permission(self, request_id: str) -> bool:
        request = await self.repository.get_permission(request_id)
        step = await self.repository.get_step(request.step_id)
        tool = self.registry.get(request.tool_name)
        expected_input = (
            self._permission_decision(tool, step.plan).tool_input if tool else step.plan.tool_input
        )
        if request.input_hash != hash_tool_input(expected_input):
            await self.repository.mark_permission_processed(request_id)
            await self.repository.set_run_status(
                request.run_id,
                RunStatus.FAILED,
                reason="permission_input_changed",
                error="Approved tool input no longer matches the planned input",
            )
            return False
        if request.tool_name != step.plan.tool_name:
            await self.repository.mark_permission_processed(request_id)
            await self.repository.set_run_status(
                request.run_id,
                RunStatus.FAILED,
                reason="permission_tool_changed",
                error="Approved tool name no longer matches the planned tool",
            )
            return False

        await self.repository.mark_permission_processed(request_id)
        if request.status is PermissionStatus.REJECTED:
            observation = Observation(
                status=ObservationStatus.DENIED,
                error_code="permission_rejected",
                message=request.feedback or "User rejected the tool call",
            )
        else:
            observation = await self.executor.execute(
                request.tool_name,
                request.tool_input,
                self._tool_context(step),
            )
        return await self._verify_and_route(step, observation)

    @staticmethod
    def _permission_decision(tool: HarnessTool, decision: PlannerDecision) -> PlannerDecision:
        """Normalize opted-in Tool inputs so the confirmation card shows all defaults."""

        if not tool.spec.include_defaults_in_permission:
            return decision
        try:
            tool_input = tool.input_model.model_validate(decision.tool_input).model_dump(
                mode="json"
            )
        except ValidationError:
            return decision
        return decision.model_copy(update={"tool_input": tool_input})

    async def _verify_and_route(
        self,
        step: AgentStep,
        observation: Observation | None,
    ) -> bool:
        if observation is not None:
            step = await self.repository.update_step(step.step_id, observation=observation)
            if observation.status is ObservationStatus.SUCCESS:
                pending_reviews = [
                    review
                    for review in await self.repository.list_reviews(step.run_id)
                    if review.created_by_step == step.step_id and review.status.value == "pending"
                ]
                if pending_reviews:
                    await self.repository.set_run_status(
                        step.run_id,
                        RunStatus.NEED_USER_INPUT,
                        reason=pending_reviews[-1].review_id,
                    )
                    return False
        context = await self._model_context(step.run_id)
        await self._record_model_invocation(step.run_id, "verifier")
        verification = await self.model.verify(context, step.plan, observation)
        if verification.status is VerificationStatus.COMPLETE:
            gaps = await self._completion_gaps(step.run_id)
            if gaps:
                verification = VerificationDecision(
                    status=VerificationStatus.CONTINUE,
                    reasoning_summary=(
                        "Deterministic completion gates found required run outputs missing."
                    ),
                    missing_requirements=gaps,
                    revision_guidance="Produce the missing grounded artifacts before finishing.",
                )
        await self.repository.update_step(step.step_id, verification=verification)
        await self.repository.append_event(
            step.run_id,
            EventType.VERIFICATION_COMPLETED,
            {"step_id": step.step_id, "verification": verification},
        )

        if verification.status is VerificationStatus.COMPLETE:
            await self.repository.set_run_status(
                step.run_id,
                RunStatus.COMPLETED,
                reason="verifier_complete",
                final_response=verification.final_response or step.plan.final_response,
            )
            return False
        if verification.status is VerificationStatus.ASK_USER:
            await self._ask_user(step, verification.question or "请补充信息。")
            return False
        repeated_failure = await self._repeated_failure_message(step.run_id)
        if repeated_failure:
            await self.repository.set_run_status(
                step.run_id,
                RunStatus.FAILED,
                reason="repeated_identical_failure",
                error=(f"The same tool action failed three consecutive times: {repeated_failure}"),
            )
            return False
        return True

    async def _completion_gaps(self, run_id: str) -> list[str]:
        files = await self.repository.list_uploaded_files(run_id)
        artifacts = await self.repository.list_artifacts(run_id)
        active_skills = set(await self.repository.list_active_skills(run_id))
        artifact_paths = {artifact.relative_path for artifact in artifacts}
        suffixes = {Path(file.original_name).suffix.lower() for file in files}
        gaps: list[str] = []
        if not any(path.endswith(".md") for path in artifact_paths):
            gaps.append("A Markdown report artifact is required")
        catalog = {spec.name for spec in self.skills.specs()}
        if (
            "markdown-report-authoring" in catalog
            and "markdown-report-authoring" not in active_skills
        ):
            gaps.append("Activate the markdown-report-authoring skill")
        if suffixes & {".set", ".vhdr"} and not any(
            path.startswith("artifacts/eeg_dataset_summary_") and path.endswith(".json")
            for path in artifact_paths
        ):
            gaps.append("A MATLAB/EEGLAB dataset summary is required for raw EEG input")
        if suffixes & {".csv", ".tsv", ".xlsx", ".json"} and (
            "artifacts/parsed_results.json" not in artifact_paths
        ):
            gaps.append("Parsed statistical evidence is required for result-table input")
        # A completed staged EEG analysis is not complete until its evidence
        # bundle is immutable and downloadable.  This prevents a model from
        # stopping after write_markdown_report at the turn limit while leaving
        # bindings/manifest/provenance absent.
        analytical_workflow = any(
            version.stage.value == "epoched"
            for version in await self.repository.list_dataset_versions(run_id)
        ) or any(
            path.startswith("artifacts/erp_") or path.startswith("artifacts/tfr_")
            for path in artifact_paths
        )
        if analytical_workflow:
            if not any(
                path.startswith("artifacts/erp_") and path.endswith("_result.json")
                for path in artifact_paths
            ):
                gaps.append("ERP result artifact is required for an epoched EEG workflow")
            if not any(
                path.startswith("artifacts/tfr_") and path.endswith("_result.json")
                for path in artifact_paths
            ):
                gaps.append("TFR result artifact is required for an epoched EEG workflow")
            for stem in ("report_bindings", "manifest", "provenance"):
                if not any(
                    path.startswith(f"artifacts/{stem}") and path.endswith(".json")
                    for path in artifact_paths
                ):
                    gaps.append(f"Final analysis bundle artifact is required: {stem}.json")
        return gaps

    async def _ask_user(self, step: AgentStep, question: str) -> None:
        self._logger.info(
            "run waiting for user input run_id=%s step_id=%s question=%s",
            step.run_id,
            step.step_id,
            question,
        )
        request = await self.repository.create_user_request(
            run_id=step.run_id,
            step_id=step.step_id,
            question=question,
        )
        await self.repository.set_run_status(
            step.run_id,
            RunStatus.NEED_USER_INPUT,
            reason=request.request_id,
        )

    async def _model_context(self, run_id: str) -> ModelContext:
        active_names = await self.repository.list_active_skills(run_id)
        visual_inputs = []
        status = getattr(self.model, "status", None)
        profile_id = getattr(status, "profile_id", None)
        modalities = getattr(status, "verified_input_modalities", ())
        consent = await self.repository.get_vision_consent(run_id)
        if (
            profile_id
            and "image" in modalities
            and consent is not None
            and consent.profile_id == profile_id
        ):
            from eeg_agent.models.base import ModelVisualInput

            visuals = [
                item
                for item in await self.repository.list_visual_evidence(run_id)
                if item.selected and item.source_kind in consent.source_kinds
            ][:4]
            for item in visuals:
                path = self.workspace.resolve_relative(run_id, item.relative_path)
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and hashlib.sha256(path.read_bytes()).hexdigest() == item.sha256
                ):
                    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                    visual_inputs.append(
                        ModelVisualInput(
                            visual_id=item.visual_id,
                            media_type=item.media_type,
                            data_url=f"data:{item.media_type};base64,{encoded}",
                            description=item.description,
                        )
                    )
        run = await self.repository.get_run(run_id)
        return ModelContext(
            run=run,
            steps=await self.repository.list_steps(run_id),
            files=await self.repository.list_uploaded_files(run_id),
            user_requests=await self.repository.list_user_requests(run_id),
            tools=self.registry.specs(),
            skill_catalog=self.skills.specs(),
            active_skills=[self.skills.activate(name) for name in active_names],
            dataset_versions=await self.repository.list_dataset_versions(run_id),
            reviews=await self.repository.list_reviews(run_id),
            visual_inputs=visual_inputs,
            paradigm=self.paradigms.get(run.goal.constraints.paradigm_id),
        )

    @staticmethod
    def _planner_phase(context: ModelContext) -> str:
        """Distinguish report authoring from an ordinary next-action plan in audit logs."""

        active_skills = {skill.name for skill in context.active_skills}
        has_grounded_tool_output = any(
            step.plan.action is PlanAction.TOOL
            and step.observation is not None
            and step.observation.status is ObservationStatus.SUCCESS
            for step in context.steps
        )
        if "markdown-report-authoring" in active_skills and has_grounded_tool_output:
            return "report_authoring"
        return "planner"

    async def _record_model_invocation(self, run_id: str, phase: str) -> None:
        """Persist provider/model evidence without storing prompts, outputs, or credentials."""

        status = getattr(self.model, "status", None)
        provider = getattr(status, "provider", "custom")
        model_name = getattr(status, "model", "custom")
        profile_id = getattr(status, "profile_id", None)
        profile_name = getattr(status, "profile_name", None)
        profile_snapshot = {
            "provider": provider,
            "model": model_name,
            "profile_id": profile_id,
            "profile_name": profile_name,
            "base_url": getattr(status, "base_url", None),
            "temperature": getattr(status, "temperature", None),
            "max_tokens": getattr(status, "max_tokens", None),
            "input_modalities": list(getattr(status, "input_modalities", ("text",))),
        }
        self._logger.info(
            "model invoked run_id=%s provider=%s model=%s phase=%s",
            run_id,
            provider,
            model_name,
            phase,
        )
        await self.repository.append_event(
            run_id,
            EventType.MODEL_INVOKED,
            {
                "provider": provider,
                "model": model_name,
                "profile_id": profile_id,
                "profile_name": profile_name,
                "profile_revision": canonical_hash(profile_snapshot),
                "profile_snapshot": profile_snapshot,
                "phase": phase,
            },
        )

    def _tool_context(self, step: AgentStep) -> ToolContext:
        return ToolContext(
            run_id=step.run_id,
            step_id=step.step_id,
            repository=self.repository,
            workspace=self.workspace,
        )

    async def _repeated_failure_message(self, run_id: str) -> str | None:
        steps = await self.repository.list_steps(run_id)
        if len(steps) < 3:
            return None
        recent = steps[-3:]
        if not all(
            step.observation is not None
            and step.observation.status in {ObservationStatus.ERROR, ObservationStatus.DENIED}
            for step in recent
        ):
            return None
        signatures = {
            json.dumps(
                {"tool": step.plan.tool_name, "input": step.plan.tool_input},
                ensure_ascii=False,
                sort_keys=True,
            )
            for step in recent
        }
        if len(signatures) != 1:
            return None
        observation = recent[-1].observation
        if observation is None:
            return None
        return observation.message or observation.error_code or "Unknown error"
