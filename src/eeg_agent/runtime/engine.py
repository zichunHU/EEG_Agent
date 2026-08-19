"""Planner-permission-tool-observation-verifier autonomous loop."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from collections.abc import Callable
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
from rag.integration.acceptance import conditional_rag_completion_gaps
from rag.integration.phase import (
    literature_requirements,
    post_analysis_rag_steps,
    rag_budget,
    scientific_analysis_phase,
)
from rag.integration.tools import persist_rag_executor_failure

_REQUIRED_SCIENTIFIC_ANALYSIS_TOOLS = frozenset({"analyze_behavior", "analyze_erp", "analyze_tfr"})
_RAG_TOOL_NAMES = frozenset({"rag_retrieve", "verify_claim"})
_SCIENTIFIC_ACTION_TOOLS = frozenset(
    {
        "apply_recording_plan",
        "recommend_analysis_config",
        "preprocess_continuous_eeg",
        "apply_continuous_preprocessing",
        "fit_ica",
        "apply_ica_decision",
        "propose_epochs",
        "apply_epoch_decision",
        "analyze_behavior",
        "analyze_erp",
        "analyze_tfr",
    }
)
_REPORT_CONTEXT_TOOLS = frozenset(
    {"write_markdown_report", "write_artifact", "assemble_analysis_bundle"}
)
_REANALYSIS_CONFIRMATION_PREFIX = "[post-rag-reanalysis:"
_PHASE_SCIENTIFIC = "scientific_analysis"
_PHASE_LITERATURE = "literature_evidence"
_PHASE_REPORT = "report_authoring"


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
        report_rag_query_limit: int = 3,
        rag_enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.repository = repository
        self.workspace = workspace
        self.registry = registry
        self.executor = executor
        self.permissions = permissions
        self.model = model
        self.skills = skills
        self.paradigms = paradigms or default_paradigm_registry()
        self.report_rag_query_limit = max(1, min(int(report_rag_query_limit), 6))
        self._rag_enabled = rag_enabled or (lambda: self.registry.get("rag_retrieve") is not None)
        self._logger = logging.getLogger(__name__)

    def _rag_is_enabled(self) -> bool:
        enabled = getattr(self, "_rag_enabled", None)
        if enabled is not None:
            return bool(enabled())
        return self.registry.get("rag_retrieve") is not None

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
                planning_context = self._planner_context(context)
                await self._record_model_invocation(
                    run_id,
                    self._planner_phase(planning_context),
                )
                decision = await self.model.plan(planning_context)
                decision = self._enforce_phase_boundaries(context, decision)
                decision = await self._enforce_report_rag_attempt(context, decision)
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
        if tool_name in _RAG_TOOL_NAMES and not self._rag_is_enabled():
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="rag_disabled",
                message="RAG is disabled by the runtime feature switch.",
            )
            return await self._verify_and_route(step, observation)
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

        tool_context = self._tool_context(step)
        observation = await self.executor.execute(
            tool_name,
            step.plan.tool_input,
            tool_context,
        )
        if (
            self._rag_is_enabled()
            and tool_name in _RAG_TOOL_NAMES
            and observation.status is not ObservationStatus.SUCCESS
        ):
            try:
                await persist_rag_executor_failure(
                    context=tool_context,
                    tool_name=tool_name,
                    raw_input=step.plan.tool_input,
                    observation=observation,
                )
            except Exception:
                # Failure to write the audit artifact must not change the original
                # RAG failure semantics; verifier/report logic can still inspect
                # the persisted step observation.
                self._logger.exception(
                    "unable to persist RAG executor failure audit run_id=%s step_id=%s",
                    step.run_id,
                    step.step_id,
                )
        return await self._verify_and_route(step, observation)

    async def _activate_skill(self, step: AgentStep) -> bool:
        name = step.plan.skill_name or ""
        if name == "literature-evidence" and not self._rag_is_enabled():
            observation = Observation(
                status=ObservationStatus.ERROR,
                error_code="rag_disabled",
                message="RAG literature evidence is disabled by the runtime feature switch.",
            )
            return await self._verify_and_route(step, observation)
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
        repeated_gap = await self._repeated_completion_gap_message(step.run_id)
        if repeated_gap:
            await self.repository.set_run_status(
                step.run_id,
                RunStatus.FAILED,
                reason="repeated_completion_gap",
                error=(
                    "The planner attempted to finish three consecutive times without resolving "
                    f"the same deterministic completion gap: {repeated_gap}"
                ),
            )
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

        # Keep deterministic completion semantics aligned with the report-boundary
        # insertion above. A failed/not-ready RAG attempt is accepted, while a
        # usable bundle still has to preserve citation/binding integrity.
        if self._rag_is_enabled() and self.registry.get("rag_retrieve") is not None:
            run = await self.repository.get_run(run_id)
            steps = await self.repository.list_steps(run_id)
            gaps.extend(
                await conditional_rag_completion_gaps(
                    run=run,
                    artifacts=artifacts,
                    workspace=self.workspace,
                    rag_available=True,
                    steps=steps,
                )
            )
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
        tools = self.registry.specs()
        skill_catalog = self.skills.specs()
        active_skills = [self.skills.activate(name) for name in active_names]
        steps = await self.repository.list_steps(run_id)
        if not self._rag_is_enabled():
            tools = [tool for tool in tools if tool.name not in _RAG_TOOL_NAMES]
            skill_catalog = [
                skill for skill in skill_catalog if skill.name != "literature-evidence"
            ]
            active_skills = [
                skill for skill in active_skills if skill.name != "literature-evidence"
            ]
            steps = [
                step
                for step in steps
                if step.plan.tool_name not in _RAG_TOOL_NAMES
                and not (
                    step.plan.action is PlanAction.ACTIVATE_SKILL
                    and step.plan.skill_name == "literature-evidence"
                )
            ]
        return ModelContext(
            run=run,
            steps=steps,
            files=await self.repository.list_uploaded_files(run_id),
            user_requests=await self.repository.list_user_requests(run_id),
            tools=tools,
            skill_catalog=skill_catalog,
            active_skills=active_skills,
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

    @staticmethod
    def _successful_scientific_analysis_tools(context: ModelContext) -> set[str]:
        return {
            str(step.plan.tool_name)
            for step in context.steps
            if step.plan.tool_name in _REQUIRED_SCIENTIFIC_ANALYSIS_TOOLS
            and step.observation is not None
            and step.observation.status is ObservationStatus.SUCCESS
        }

    @classmethod
    def _all_scientific_analyses_complete(cls, context: ModelContext) -> bool:
        """Require behavior, ERP, and TFR numerical analysis before literature retrieval."""

        return _REQUIRED_SCIENTIFIC_ANALYSIS_TOOLS <= cls._successful_scientific_analysis_tools(
            context
        )

    @staticmethod
    def _scientific_analysis_phase_has_results(context: ModelContext) -> bool:
        """Return whether at least one scientific analysis reached a terminal observation.

        A report-boundary decision means the planner has left numerical analysis. Literature
        retrieval must follow that phase, but it must not require every optional analysis to
        succeed: partial and failed analyses are themselves reportable outcomes.
        """

        return bool(scientific_analysis_phase(context.steps).has_ended)

    @staticmethod
    def _latest_successful_scientific_analysis_sequence(context: ModelContext) -> int | None:
        sequences = [
            int(step.sequence)
            for step in context.steps
            if step.plan.tool_name in _REQUIRED_SCIENTIFIC_ANALYSIS_TOOLS
            and step.observation is not None
            and step.observation.status is ObservationStatus.SUCCESS
        ]
        return max(sequences) if sequences else None

    @staticmethod
    def _latest_terminal_scientific_analysis_sequence(context: ModelContext) -> int | None:
        sequence = scientific_analysis_phase(context.steps).latest_terminal_sequence
        return int(sequence) if sequence is not None else None

    @staticmethod
    def _latest_rag_sequence(context: ModelContext) -> int | None:
        sequences = [
            int(step.sequence) for step in context.steps if step.plan.tool_name in _RAG_TOOL_NAMES
        ]
        return max(sequences) if sequences else None

    @classmethod
    def _scientific_analysis_frozen(cls, context: ModelContext) -> tuple[bool, int | None]:
        """Freeze scientific tools once post-analysis literature retrieval has started."""

        if not cls._scientific_analysis_phase_has_results(context):
            return False, None
        latest_analysis = cls._latest_terminal_scientific_analysis_sequence(context)
        latest_rag = cls._latest_rag_sequence(context)
        if latest_analysis is None or latest_rag is None or latest_rag <= latest_analysis:
            return False, None
        return True, latest_rag

    @staticmethod
    def _reanalysis_authorized(context: ModelContext, rag_sequence: int) -> bool:
        """Return true only for an explicit answer to this exact post-RAG freeze gate."""

        marker = f"{_REANALYSIS_CONFIRMATION_PREFIX}{rag_sequence}]"
        affirmative = (
            "reanalyze",
            "re-analyze",
            "reanalyse",
            "重新分析",
            "重新跑",
            "重新计算",
            "确认",
            "同意",
            "yes",
        )
        for request in reversed(context.user_requests):
            if marker not in request.question or not request.answer:
                continue
            answer = " ".join(str(request.answer).strip().casefold().split())
            return any(token in answer for token in affirmative)
        return False

    @classmethod
    def _reanalysis_cycle_active(cls, context: ModelContext) -> tuple[bool, int | None]:
        """Detect a user-authorized scientific cycle that follows an older RAG phase."""

        latest_analysis = cls._latest_terminal_scientific_analysis_sequence(context)
        latest_rag = cls._latest_rag_sequence(context)
        if latest_analysis is None or latest_rag is None or latest_analysis <= latest_rag:
            return False, None
        if not cls._reanalysis_authorized(context, latest_rag):
            return False, None
        return True, latest_rag

    @staticmethod
    def _strip_rag_influence_from_planner_context(
        context: ModelContext,
        *,
        strip_report_steps: bool,
    ) -> ModelContext:
        """Hide literature evidence from scientific planning without mutating Run history."""

        tools = [tool for tool in context.tools if tool.name not in _RAG_TOOL_NAMES]
        skill_catalog = [
            skill for skill in context.skill_catalog if skill.name != "literature-evidence"
        ]
        active_skills = [
            skill for skill in context.active_skills if skill.name != "literature-evidence"
        ]
        steps = context.steps
        if strip_report_steps:
            steps = [
                step
                for step in context.steps
                if step.plan.tool_name not in (_RAG_TOOL_NAMES | _REPORT_CONTEXT_TOOLS)
                and not (
                    step.plan.action is PlanAction.ACTIVATE_SKILL
                    and step.plan.skill_name == "literature-evidence"
                )
            ]
        return context.model_copy(
            update={
                "steps": steps,
                "tools": tools,
                "skill_catalog": skill_catalog,
                "active_skills": active_skills,
            }
        )

    @classmethod
    def _analysis_phase(cls, context: ModelContext) -> str:
        """Return the deterministic scientific -> literature -> report phase."""

        latest_analysis = cls._latest_terminal_scientific_analysis_sequence(context)
        latest_rag = cls._latest_rag_sequence(context)
        if latest_rag is None or latest_analysis is None or latest_rag <= latest_analysis:
            return _PHASE_SCIENTIFIC
        if any(
            int(step.sequence) > latest_rag
            and (
                step.plan.tool_name in _REPORT_CONTEXT_TOOLS
                or (
                    step.plan.action is PlanAction.ACTIVATE_SKILL
                    and step.plan.skill_name == "markdown-report-authoring"
                )
            )
            for step in context.steps
        ):
            return _PHASE_REPORT
        return _PHASE_LITERATURE

    @classmethod
    def _planner_context(cls, context: ModelContext) -> ModelContext:
        """Sanitize RAG/report evidence during an explicitly authorized re-analysis cycle."""

        # Keep RAG visible to the planner; the report boundary handles the mandatory lookup.
        frozen, freeze_rag_sequence = cls._scientific_analysis_frozen(context)
        if (
            frozen
            and freeze_rag_sequence is not None
            and cls._reanalysis_authorized(context, freeze_rag_sequence)
        ):
            return cls._strip_rag_influence_from_planner_context(
                context,
                strip_report_steps=True,
            )
        reanalysis_active, _ = cls._reanalysis_cycle_active(context)
        if reanalysis_active:
            return cls._strip_rag_influence_from_planner_context(
                context,
                strip_report_steps=True,
            )
        return context

    @classmethod
    def _enforce_phase_boundaries(
        cls,
        context: ModelContext,
        decision: PlannerDecision,
    ) -> PlannerDecision:
        """Keep literature out of scientific analysis and freeze analysis after RAG starts."""

        is_rag_action = decision.action is PlanAction.TOOL and decision.tool_name in _RAG_TOOL_NAMES
        is_rag_skill = (
            decision.action is PlanAction.ACTIVATE_SKILL
            and decision.skill_name == "literature-evidence"
        )
        if (
            False
            and (is_rag_action or is_rag_skill)
            and not cls._all_scientific_analyses_complete(context)
        ):
            return PlannerDecision(
                reasoning_summary=(
                    "RAG is blocked until analyze_behavior, analyze_erp, and analyze_tfr have all "
                    "completed successfully for the current scientific-analysis cycle."
                ),
                action=PlanAction.ASK_USER,
                question=(
                    "RAG 检索已被运行时阻止：必须先完成 behavior、ERP 和 TFR 数值分析。"
                    "请继续当前科学分析流程；在三项分析完成前不会调用文献检索。"
                ),
            )

        if (
            decision.action is not PlanAction.TOOL
            or decision.tool_name not in _SCIENTIFIC_ACTION_TOOLS
        ):
            return decision
        frozen, rag_sequence = cls._scientific_analysis_frozen(context)
        if not frozen or rag_sequence is None:
            return decision
        if cls._reanalysis_authorized(context, rag_sequence):
            return decision
        marker = f"{_REANALYSIS_CONFIRMATION_PREFIX}{rag_sequence}]"
        return PlannerDecision(
            reasoning_summary=(
                "Scientific analysis is frozen because the post-analysis literature phase has "
                "already started; RAG evidence must not influence EEG/ERP/TFR computation."
            ),
            action=PlanAction.ASK_USER,
            question=(
                f"{marker} 已进入文献证据阶段，当前 Run 的 recording/preprocessing/ICA/epoch/"
                "behavior/ERP/TFR/statistics 已冻结，不会执行新的科学分析工具。若你确实要重新分析，"
                "请明确回复 `REANALYZE`（或“重新分析”）；授权后新的科学规划会自动屏蔽既有 RAG/报告"
                "内容，并在重新分析完成后重新进入一轮新的 RAG 阶段。否则请回复 NO。"
            ),
        )

    @staticmethod
    def _observed_rag_focus(context: ModelContext) -> tuple[list[str], list[str], list[str]]:
        conditions: list[str] = []
        components: list[str] = []
        bands: list[str] = []
        seen_conditions: set[str] = set()
        seen_components: set[str] = set()
        seen_bands: set[str] = set()

        if context.paradigm is not None:
            for condition in context.paradigm.conditions:
                value = str(condition).strip()
                if value and value not in seen_conditions:
                    seen_conditions.add(value)
                    conditions.append(value)

        for step in context.steps:
            if step.observation is None or step.observation.status is not ObservationStatus.SUCCESS:
                continue
            content = step.observation.content
            if not isinstance(content, dict):
                continue
            result = content.get("result") if isinstance(content.get("result"), dict) else content
            if not isinstance(result, dict):
                continue
            if step.plan.tool_name == "analyze_erp":
                rows = result.get("components", [])
                if isinstance(rows, list):
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        component = str(row.get("component") or "").strip()
                        condition = str(row.get("condition") or "").strip()
                        reference = str(row.get("reference") or "").strip()
                        if component and component not in seen_components:
                            seen_components.add(component)
                            components.append(component)
                        for value in (condition, reference):
                            if value and value not in seen_conditions:
                                seen_conditions.add(value)
                                conditions.append(value)
            elif step.plan.tool_name == "analyze_tfr":
                summary = result.get("summary", [])
                if isinstance(summary, list):
                    for row in summary:
                        if not isinstance(row, dict):
                            continue
                        condition = str(row.get("condition") or "").strip()
                        if condition and condition not in seen_conditions:
                            seen_conditions.add(condition)
                            conditions.append(condition)
                        for key, value in row.items():
                            if key.endswith("_db") and isinstance(value, int | float):
                                band = key.removesuffix("_db")
                                if band and band not in seen_bands:
                                    seen_bands.add(band)
                                    bands.append(band)
        return conditions[:6], components[:6], bands[:6]

    @classmethod
    def _mandatory_rag_fallback_decision(
        cls,
        context: ModelContext,
        *,
        attempted_queries: set[str],
        reason: str,
    ) -> PlannerDecision:
        """Create one grounded emergency query when the dedicated query planner cannot comply."""

        conditions, components, bands = cls._observed_rag_focus(context)
        terms: list[str] = []
        if context.paradigm is not None:
            terms.append(context.paradigm.name)
        terms.extend(conditions)
        terms.extend(components)
        terms.extend(bands)
        terms.extend(
            ["EEG", "empirical literature", "methodological interpretation", "limitations"]
        )
        query = " ".join(term for term in terms if str(term).strip())
        if not query:
            query = "EEG empirical literature methodological interpretation limitations"
        normalized = " ".join(query.split()).casefold()
        suffix = 2
        while normalized in attempted_queries:
            query = f"{query} additional independent evidence {suffix}"
            normalized = " ".join(query.split()).casefold()
            suffix += 1

        valid_conditions, valid_components, valid_bands = cls._validated_rag_focus(
            context,
            conditions,
            components,
            bands,
        )
        query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]
        return PlannerDecision(
            reasoning_summary=(
                "The mandatory first post-analysis literature attempt is enforced with a "
                f"grounded fallback query because the dedicated RAG query planner {reason}."
            ),
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={
                "query": query,
                "query_tag": f"mandatory-fallback-{query_hash}",
                "top_k": 6,
                "retrieval_strategy": "fast",
                "focus_conditions": valid_conditions,
                "focus_components": valid_components,
                "focus_frequency_bands": valid_bands,
            },
            expected_observation=(
                "Traceable literature evidence for the mandatory post-analysis lookup, or a "
                "non-blocking failed/not_ready result with an auditable reason."
            ),
        )

    async def _enforce_report_rag_attempt(
        self,
        context: ModelContext,
        decision: PlannerDecision,
    ) -> PlannerDecision:
        """Insert RAG after the scientific-analysis phase has ended.

        The first post-analysis retrieval is a hard runtime requirement when RAG is enabled.
        The dedicated LLM chooses the query whenever possible; if it fails, declines the mandatory
        lookup, or returns an unusable first query, the runtime inserts a grounded fallback query
        rather than relying on a later completion-gap loop. Later retrievals remain optional and
        stop on planner failure or duplicate queries. The configured limit is a hard maximum of 6.
        """

        if context.run.goal.constraints.evidence_mode.value == "disabled":
            return decision
        if not self._rag_is_enabled() or self.registry.get("rag_retrieve") is None:
            return decision
        requirements = literature_requirements(run=context.run, steps=context.steps)
        if not (requirements.literature_required or requirements.post_analysis_literature_required):
            return decision

        report_boundary = (
            decision.action is PlanAction.FINISH
            or (
                decision.action is PlanAction.ACTIVATE_SKILL
                and decision.skill_name == "markdown-report-authoring"
            )
            or (
                decision.action is PlanAction.TOOL
                and decision.tool_name in {"write_markdown_report", "assemble_analysis_bundle"}
            )
        )
        if not report_boundary:
            return decision
        active_skills = {skill.name for skill in context.active_skills}
        skill_catalog = {skill.name for skill in context.skill_catalog}
        if "literature-evidence" in skill_catalog and "literature-evidence" not in active_skills:
            phase = scientific_analysis_phase(context.steps)
            phase_summary = (
                f"successful={sorted(phase.successful_tools)}, "
                f"failed={sorted(phase.failed_tools)}, not_run={sorted(phase.not_run_tools)}"
                if requirements.post_analysis_literature_required
                else "no scientific analysis; goal-level literature support is required"
            )
            return PlannerDecision(
                reasoning_summary=(
                    f"Activate literature evidence at the report boundary ({phase_summary})."
                ),
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="literature-evidence",
                expected_observation="The literature-evidence skill is active.",
            )

        post_rag_steps = (
            post_analysis_rag_steps(context.steps, tool_name="rag_retrieve")
            if requirements.post_analysis_literature_required
            else [step for step in context.steps if step.plan.tool_name == "rag_retrieve"]
        )
        query_limit = max(1, min(int(getattr(self, "report_rag_query_limit", 3)), 6))
        rag_tool = self.registry.get("rag_retrieve")
        max_total = int(getattr(rag_tool, "max_calls_per_run", 10))
        budget = rag_budget(context.steps, max_total=max_total, max_report=query_limit)
        report_attempts = (
            budget.post_analysis_retrieval_attempts
            if requirements.post_analysis_literature_required
            else budget.retrieval_attempts
        )
        remaining_report = max(
            0,
            min(query_limit - report_attempts, budget.remaining_total),
        )
        if remaining_report <= 0:
            return decision

        attempted_query_texts = [
            str(step.plan.tool_input.get("query") or "").strip()
            for step in post_rag_steps
            if isinstance(step.plan.tool_input, dict)
            and str(step.plan.tool_input.get("query") or "").strip()
        ]
        attempted_queries = {" ".join(query.split()).casefold() for query in attempted_query_texts}
        retrieval_required = not post_rag_steps

        try:
            await self._record_model_invocation(context.run.run_id, "rag_query_planner")
            rag_decision = await self.model.plan_rag_retrieval(
                context,
                max_queries_remaining=remaining_report,
                retrieval_required=retrieval_required,
                excluded_queries=attempted_query_texts,
            )
        except Exception as exc:
            self._logger.exception(
                "RAG query planner failed non-blockingly run_id=%s required=%s exception=%s",
                context.run.run_id,
                retrieval_required,
                exc,
            )
            if retrieval_required:
                return self._mandatory_rag_fallback_decision(
                    context,
                    attempted_queries=attempted_queries,
                    reason=f"failed with {type(exc).__name__}",
                )
            return decision

        if not rag_decision.should_retrieve or rag_decision.request is None:
            if retrieval_required:
                self._logger.warning(
                    "RAG query planner declined mandatory first retrieval; using grounded fallback "
                    "run_id=%s",
                    context.run.run_id,
                )
                return self._mandatory_rag_fallback_decision(
                    context,
                    attempted_queries=attempted_queries,
                    reason="declined the required retrieval",
                )
            return decision

        request = rag_decision.request
        normalized_query = " ".join(request.query.split()).casefold()
        if not normalized_query or normalized_query in attempted_queries:
            if retrieval_required:
                return self._mandatory_rag_fallback_decision(
                    context,
                    attempted_queries=attempted_queries,
                    reason="returned an empty or duplicate query",
                )
            self._logger.info(
                "RAG query planner returned an empty/duplicate optional query; stopping additional "
                "retrievals run_id=%s duplicate=%s",
                context.run.run_id,
                bool(normalized_query in attempted_queries),
            )
            return decision

        focus_conditions, focus_components, focus_bands = self._validated_rag_focus(
            context,
            request.focus_conditions,
            request.focus_components,
            request.focus_frequency_bands,
        )
        query_hash = hashlib.sha256(request.query.encode("utf-8")).hexdigest()[:12]
        query_tag = f"llm-{query_hash}"
        self._logger.info(
            "inserting LLM-selected post-analysis RAG query run_id=%s tag=%s strategy=%s "
            "purpose=%s original_action=%s original_tool=%s",
            context.run.run_id,
            query_tag,
            request.retrieval_strategy,
            request.purpose,
            decision.action,
            decision.tool_name,
        )
        return PlannerDecision(
            reasoning_summary=(
                "The dedicated LLM literature-query planner selected the next evidence gap "
                "after the scientific-analysis phase ended."
            ),
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={
                "query": request.query,
                "query_tag": query_tag,
                "top_k": request.top_k,
                "retrieval_strategy": request.retrieval_strategy,
                "focus_conditions": focus_conditions,
                "focus_components": focus_components,
                "focus_frequency_bands": focus_bands,
            },
            expected_observation=(
                "Traceable literature evidence for the LLM-selected question, or a non-blocking "
                "not_ready result with an auditable reason."
            ),
        )

    @staticmethod
    def _validated_rag_focus(
        context: ModelContext,
        conditions: list[str],
        components: list[str],
        frequency_bands: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """Drop hallucinated focus identifiers without changing the LLM query text."""

        allowed_conditions: set[str] = set()
        if context.paradigm is not None:
            allowed_conditions.update(str(key) for key in context.paradigm.conditions)

        allowed_components: set[str] = set()
        allowed_bands: set[str] = set()
        for step in context.steps:
            if step.observation is None or step.observation.status is not ObservationStatus.SUCCESS:
                continue
            content = step.observation.content
            if not isinstance(content, dict):
                continue
            result = content.get("result") if isinstance(content.get("result"), dict) else content
            if not isinstance(result, dict):
                continue
            if step.plan.tool_name == "analyze_erp":
                rows = result.get("components", [])
                if isinstance(rows, list):
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        component = str(row.get("component") or "").strip()
                        condition = str(row.get("condition") or "").strip()
                        reference = str(row.get("reference") or "").strip()
                        if component:
                            allowed_components.add(component)
                        if condition:
                            allowed_conditions.add(condition)
                        if reference:
                            allowed_conditions.add(reference)
            elif step.plan.tool_name == "analyze_tfr":
                summary = result.get("summary", [])
                if isinstance(summary, list):
                    for row in summary:
                        if not isinstance(row, dict):
                            continue
                        condition = str(row.get("condition") or "").strip()
                        if condition:
                            allowed_conditions.add(condition)
                        for key, value in row.items():
                            if key.endswith("_db") and isinstance(value, int | float):
                                allowed_bands.add(key.removesuffix("_db"))

        def bounded(values: list[str], allowed: set[str]) -> list[str]:
            result: list[str] = []
            seen: set[str] = set()
            for raw in values:
                value = str(raw).strip()
                if not value or value not in allowed or value in seen:
                    continue
                seen.add(value)
                result.append(value)
                if len(result) >= 6:
                    break
            return result

        return (
            bounded(conditions, allowed_conditions),
            bounded(components, allowed_components),
            bounded(frequency_bands, allowed_bands),
        )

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

    async def _repeated_completion_gap_message(self, run_id: str) -> str | None:
        """Stop identical rejected FINISH decisions from exhausting the turn budget."""

        steps = await self.repository.list_steps(run_id)
        if len(steps) < 3:
            return None
        recent = steps[-3:]
        if not all(
            step.plan.action is PlanAction.FINISH
            and step.verification is not None
            and step.verification.status is VerificationStatus.CONTINUE
            and step.verification.missing_requirements
            for step in recent
        ):
            return None
        signatures = {
            tuple(sorted(set(step.verification.missing_requirements)))
            for step in recent
            if step.verification is not None
        }
        if len(signatures) != 1:
            return None
        return "; ".join(next(iter(signatures)))
