from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from eeg_agent.domain import (
    ActiveSkill,
    AgentStep,
    EvidenceMode,
    Observation,
    ObservationStatus,
    PlanAction,
    PlannerDecision,
    RunConstraints,
    RunGoal,
    RunRecord,
    RunStatus,
    SkillSpec,
    VerificationDecision,
    VerificationStatus,
)
from eeg_agent.models import MockModelClient, ModelContext, RagQueryRequest, RagRetrievalDecision
from eeg_agent.models import mock as mock_module
from eeg_agent.paradigms import default_paradigm_registry
from eeg_agent.runtime.engine import RunEngine
from rag.integration.acceptance import conditional_rag_completion_gaps


def _run() -> RunRecord:
    now = datetime.now(UTC)
    return RunRecord(
        run_id="run_raggate",
        goal=RunGoal(
            goal="完成 ERP/TFR 分析并生成解释报告",
            constraints=RunConstraints(
                paradigm_id="sub03-ui",
                evidence_mode=EvidenceMode.AUTO,
            ),
        ),
        status=RunStatus.RUNNING,
        max_turns=30,
        turn_count=4,
        created_at=now,
        updated_at=now,
    )


def _step(
    sequence: int,
    tool_name: str,
    status: ObservationStatus,
) -> AgentStep:
    now = datetime.now(UTC)
    return AgentStep(
        step_id=f"step_{sequence}",
        run_id="run_raggate",
        sequence=sequence,
        plan=PlannerDecision(
            reasoning_summary=tool_name,
            action=PlanAction.TOOL,
            tool_name=tool_name,
            tool_input={},
        ),
        observation=Observation(
            status=status,
            content=(
                {
                    "result": {
                        "reference_condition": "correct_ui",
                        "components": [
                            {
                                "component": "N400",
                                "condition": "semantic_error",
                                "reference": "correct_ui",
                                "mean_difference_uv": -10.02,
                                "cohens_d": -0.16,
                                "permutation_p_holm": 1.0,
                            },
                            {
                                "component": "P3b_LPC",
                                "condition": "missing_information",
                                "reference": "correct_ui",
                                "mean_difference_uv": -20.99,
                                "cohens_d": -0.20,
                                "permutation_p_holm": 1.0,
                            },
                        ],
                    }
                }
                if tool_name == "analyze_erp" and status is ObservationStatus.SUCCESS
                else {
                    "result": {
                        "summary": [
                            {
                                "channel": "Fz",
                                "condition": "21",
                                "theta_db": 0.53,
                                "alpha_db": -0.64,
                            },
                            {
                                "channel": "Fz",
                                "condition": "24",
                                "theta_db": 1.00,
                                "alpha_db": -0.05,
                            },
                        ]
                    }
                }
                if tool_name == "analyze_tfr" and status is ObservationStatus.SUCCESS
                else {"summary": "observed analysis output"}
                if status is ObservationStatus.SUCCESS
                else None
            ),
            error_code="rag_unavailable" if status is ObservationStatus.ERROR else None,
            message="RAG unavailable" if status is ObservationStatus.ERROR else None,
        ),
        created_at=now,
        updated_at=now,
    )


def _context(*, active_literature: bool, steps: list[AgentStep]) -> ModelContext:
    active = []
    if active_literature:
        active.append(
            ActiveSkill(
                name="literature-evidence",
                description="RAG evidence",
                allowed_tools=["rag_retrieve", "verify_claim"],
                instructions="Use RAG for literature evidence.",
            )
        )
    return ModelContext(
        run=_run(),
        steps=steps,
        skill_catalog=[
            SkillSpec(
                name="literature-evidence",
                description="RAG evidence",
                allowed_tools=["rag_retrieve", "verify_claim"],
            )
        ],
        active_skills=active,
        paradigm=default_paradigm_registry().get("sub03-ui"),
    )


def _completed_analysis_steps() -> list[AgentStep]:
    """Return the full numerical-analysis prerequisite for report-boundary RAG."""

    return [
        _step(1, "analyze_behavior", ObservationStatus.SUCCESS),
        _step(2, "analyze_erp", ObservationStatus.SUCCESS),
        _step(3, "analyze_tfr", ObservationStatus.SUCCESS),
    ]


class _EventRepo:
    async def append_event(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs


class _RagPlanningModel:
    def __init__(self, decisions: list[RagRetrievalDecision] | None = None) -> None:
        self.decisions = list(decisions or [])
        self.calls: list[tuple[int, bool, list[str]]] = []
        self.status = SimpleNamespace(provider="test", model="rag-planner")

    async def plan_rag_retrieval(
        self,
        context: ModelContext,
        *,
        max_queries_remaining: int,
        retrieval_required: bool,
        excluded_queries: list[str],
    ) -> RagRetrievalDecision:
        del context
        self.calls.append((max_queries_remaining, retrieval_required, excluded_queries))
        if self.decisions:
            return self.decisions.pop(0)
        return RagRetrievalDecision(
            reasoning_summary="No additional evidence gap.",
            should_retrieve=False,
            request=None,
        )


def _rag_yes(
    query: str,
    *,
    strategy: str = "fast",
    conditions: list[str] | None = None,
    components: list[str] | None = None,
    bands: list[str] | None = None,
) -> RagRetrievalDecision:
    return RagRetrievalDecision(
        reasoning_summary="Retrieve the most relevant unresolved literature evidence.",
        should_retrieve=True,
        request=RagQueryRequest(
            query=query,
            purpose="Ground the current EEG interpretation in traceable literature.",
            retrieval_strategy=cast(Any, strategy),
            top_k=5,
            focus_conditions=conditions or [],
            focus_components=components or [],
            focus_frequency_bands=bands or [],
        ),
    )


def _rag_no() -> RagRetrievalDecision:
    return RagRetrievalDecision(
        reasoning_summary="Existing literature evidence is sufficient.",
        should_retrieve=False,
        request=None,
    )


def _engine(*decisions: RagRetrievalDecision) -> RunEngine:
    engine = object.__new__(RunEngine)
    unsafe = cast(Any, engine)
    unsafe.registry = SimpleNamespace(get=lambda name: object() if name == "rag_retrieve" else None)
    unsafe._logger = logging.getLogger("test.rag_report_gate")
    unsafe.repository = _EventRepo()
    unsafe.model = _RagPlanningModel(list(decisions))
    unsafe.report_rag_query_limit = 3
    return engine


def _report_decision() -> PlannerDecision:
    return PlannerDecision(
        reasoning_summary="write final report",
        action=PlanAction.TOOL,
        tool_name="write_markdown_report",
        tool_input={"content": "# report"},
    )


def test_engine_phase_guards_freeze_analysis_and_strip_rag_context() -> None:
    context = _context(active_literature=True, steps=_completed_analysis_steps())
    assert RunEngine._all_scientific_analyses_complete(context)
    assert RunEngine._latest_successful_scientific_analysis_sequence(context) == 3
    assert RunEngine._latest_rag_sequence(context) is None
    assert RunEngine._scientific_analysis_frozen(context) == (False, None)
    assert RunEngine._analysis_phase(context) == "scientific_analysis"

    rag = _step(4, "rag_retrieve", ObservationStatus.SUCCESS)
    report = _step(5, "write_markdown_report", ObservationStatus.SUCCESS)
    frozen = context.model_copy(update={"steps": [*context.steps, rag, report]})
    assert RunEngine._scientific_analysis_frozen(frozen) == (True, 4)
    assert RunEngine._analysis_phase(frozen) == "report_authoring"
    sanitized = RunEngine._strip_rag_influence_from_planner_context(frozen, strip_report_steps=True)
    assert all(
        step.plan.tool_name not in {"rag_retrieve", "write_markdown_report"}
        for step in sanitized.steps
    )


def test_engine_reanalysis_authorization_requires_exact_marker_and_affirmative_answer() -> None:
    base = _context(active_literature=True, steps=_completed_analysis_steps())
    request = SimpleNamespace(
        question="[post-rag-reanalysis:4] confirm",
        answer="yes, reanalyze",
    )
    authorized = base.model_copy(update={"user_requests": [request]})
    assert RunEngine._reanalysis_authorized(authorized, 4)
    denied = base.model_copy(
        update={"user_requests": [SimpleNamespace(question="wrong marker", answer="yes")]}
    )
    assert not RunEngine._reanalysis_authorized(denied, 4)


def test_phase_boundaries_allow_rag_before_scientific_analyses_complete() -> None:
    context = _context(active_literature=False, steps=[])
    decision = PlannerDecision(
        reasoning_summary="retrieve",
        action=PlanAction.TOOL,
        tool_name="rag_retrieve",
        tool_input={"query": "EEG"},
    )
    blocked = RunEngine._enforce_phase_boundaries(context, decision)
    assert blocked.action is PlanAction.TOOL


def test_phase_boundaries_require_confirmation_for_post_rag_scientific_tool() -> None:
    context = _context(
        active_literature=True,
        steps=[*_completed_analysis_steps(), _step(4, "rag_retrieve", ObservationStatus.SUCCESS)],
    )
    decision = PlannerDecision(
        reasoning_summary="reanalyze",
        action=PlanAction.TOOL,
        tool_name="analyze_erp",
        tool_input={},
    )
    blocked = RunEngine._enforce_phase_boundaries(context, decision)
    assert blocked.action is PlanAction.ASK_USER
    assert "post-rag-reanalysis" in (blocked.question or "")


def test_phase_boundaries_allow_non_scientific_and_authorized_reanalysis() -> None:
    context = _context(
        active_literature=True,
        steps=[*_completed_analysis_steps(), _step(4, "rag_retrieve", ObservationStatus.SUCCESS)],
    )
    non_scientific = PlannerDecision(
        reasoning_summary="finish", action=PlanAction.FINISH, final_response="ok"
    )
    assert RunEngine._enforce_phase_boundaries(context, non_scientific).action is PlanAction.FINISH
    authorized = context.model_copy(
        update={
            "user_requests": [
                SimpleNamespace(question="[post-rag-reanalysis:4]", answer="REANALYZE")
            ]
        }
    )
    scientific = PlannerDecision(
        reasoning_summary="reanalyze",
        action=PlanAction.TOOL,
        tool_name="analyze_erp",
        tool_input={},
    )
    assert RunEngine._enforce_phase_boundaries(authorized, scientific).action is PlanAction.TOOL


def test_mock_preprocessing_helpers_cover_defaults_and_reports() -> None:
    assert mock_module._parse_overrides("default") == {}
    assert mock_module._parse_overrides('{"asr_enabled": true}') == {"asr_enabled": True}
    with pytest.raises(ValueError):
        mock_module._parse_overrides("[]")
    assert mock_module._safe_report_stem("  ") == "eeg_dataset"
    assert mock_module._safe_report_stem("A/B C") == "A_B_C"
    assert mock_module._list_value({}, "x") == []
    report = mock_module._render_inspection_report(
        {"dataset_name": "demo", "warnings": []}, "demo.set"
    )
    assert "demo" in report
    assert mock_module._preprocessing_requested("please preprocess continuous EEG")
    assert not mock_module._preprocessing_requested("inspect dataset")
    step = _step(1, "apply_continuous_preprocessing", ObservationStatus.SUCCESS)
    step = step.model_copy(
        update={
            "observation": Observation(
                status=ObservationStatus.SUCCESS,
                content={"artifacts": [{"relative_path": "artifacts/clean.set"}]},
            )
        }
    )
    rendered = mock_module._render_preprocessing_report(
        _context(active_literature=False, steps=[step])
    )
    assert "artifacts/clean.set" in rendered


def test_engine_observed_rag_focus_extracts_erp_tfr_metadata() -> None:
    erp = _step(1, "analyze_erp", ObservationStatus.SUCCESS)
    erp = erp.model_copy(
        update={
            "observation": Observation(
                status=ObservationStatus.SUCCESS,
                content={
                    "result": {
                        "components": [
                            {"component": "P300", "condition": "target", "reference": "standard"}
                        ]
                    }
                },
            )
        }
    )
    tfr = _step(2, "analyze_tfr", ObservationStatus.SUCCESS)
    tfr = tfr.model_copy(
        update={
            "observation": Observation(
                status=ObservationStatus.SUCCESS,
                content={"result": {"summary": [{"condition": "target", "alpha_db": 1.2}]}},
            )
        }
    )
    conditions, components, bands = RunEngine._observed_rag_focus(
        _context(active_literature=True, steps=[erp, tfr])
    )
    assert "target" in conditions
    assert components == ["P300"]
    assert bands == ["alpha"]


def test_mock_tool_history_helpers_distinguish_success_and_path() -> None:
    step = _step(1, "inspect_eeg_bundle", ObservationStatus.SUCCESS)
    context = _context(active_literature=False, steps=[step])
    assert mock_module._successful_tool(context, "inspect_eeg_bundle")
    assert (
        mock_module._successful_tool_for_path(context, "inspect_eeg_bundle", "missing.set") is False
    )


@pytest.mark.asyncio
async def test_mock_generic_planner_fallback_is_safe() -> None:
    model = MockModelClient()
    decision = await model.plan(_context(active_literature=False, steps=[]))
    assert decision.action in {PlanAction.TOOL, PlanAction.FINISH, PlanAction.ACTIVATE_SKILL}


@pytest.mark.asyncio
async def test_mock_rag_planner_handles_budget_missing_analysis_and_duplicate_paths() -> None:
    model = MockModelClient()
    context = _context(active_literature=True, steps=[])

    exhausted = await model.plan_rag_retrieval(
        context, max_queries_remaining=0, retrieval_required=True
    )
    missing = await model.plan_rag_retrieval(
        context, max_queries_remaining=2, retrieval_required=True
    )
    assert exhausted.should_retrieve is False
    assert missing.should_retrieve is False

    completed = _context(
        active_literature=True,
        steps=_completed_analysis_steps(),
    )
    first = await model.plan_rag_retrieval(
        completed, max_queries_remaining=2, retrieval_required=True
    )
    assert first.should_retrieve is True
    assert first.request is not None
    fallback_query = (
        f"{completed.run.goal.goal} EEG empirical literature interpretation limitations"
    )
    duplicate = await model.plan_rag_retrieval(
        completed,
        max_queries_remaining=1,
        retrieval_required=False,
        excluded_queries=[first.request.query, fallback_query],
    )
    assert duplicate.should_retrieve is False


@pytest.mark.asyncio
async def test_mock_rag_planner_stops_after_existing_post_analysis_attempt() -> None:
    model = MockModelClient()
    steps = [*_completed_analysis_steps()]
    first = await model.plan_rag_retrieval(
        _context(active_literature=True, steps=steps),
        max_queries_remaining=2,
        retrieval_required=True,
    )
    assert first.request is not None
    steps.append(_step(4, "rag_retrieve", ObservationStatus.SUCCESS))
    stopped = await model.plan_rag_retrieval(
        _context(active_literature=True, steps=steps),
        max_queries_remaining=1,
        retrieval_required=False,
    )
    assert stopped.should_retrieve is False


@pytest.mark.asyncio
async def test_mock_verifier_covers_finish_error_and_progress_paths() -> None:
    model = MockModelClient()
    context = _context(active_literature=False, steps=[])
    finished = await model.verify(
        context,
        PlannerDecision(
            reasoning_summary="done",
            action=PlanAction.FINISH,
            final_response="complete",
        ),
        None,
    )
    assert finished.status.value == "complete"
    error = await model.verify(
        context,
        _report_decision(),
        Observation(status=ObservationStatus.ERROR, message="failed"),
    )
    assert error.status.value == "continue"
    progress = await model.verify(context, _report_decision(), None)
    assert progress.status.value == "continue"


@pytest.mark.asyncio
async def test_report_boundary_activates_rag_skill_before_llm_query_planning() -> None:
    engine = _engine()
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=False,
            steps=_completed_analysis_steps(),
        ),
        _report_decision(),
    )
    assert decision.action is PlanAction.ACTIVATE_SKILL
    assert decision.skill_name == "literature-evidence"
    assert cast(Any, engine).model.calls == []


@pytest.mark.asyncio
async def test_interpretive_report_without_analysis_activates_general_literature_rag() -> None:
    engine = _engine()
    report = _report_decision()

    decision = await engine._enforce_report_rag_attempt(
        _context(active_literature=False, steps=[]),
        report,
    )

    assert decision.action is PlanAction.ACTIVATE_SKILL
    assert decision.skill_name == "literature-evidence"
    assert cast(Any, engine).model.calls == []


@pytest.mark.asyncio
async def test_report_boundary_allows_rag_after_partial_failed_analysis_phase() -> None:
    engine = _engine()
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=False,
            steps=[
                _step(1, "analyze_erp", ObservationStatus.SUCCESS),
                _step(2, "analyze_tfr", ObservationStatus.ERROR),
            ],
        ),
        _report_decision(),
    )

    assert decision.action is PlanAction.ACTIVATE_SKILL
    assert decision.skill_name == "literature-evidence"


@pytest.mark.asyncio
async def test_pre_analysis_rag_does_not_satisfy_report_boundary_requirement() -> None:
    engine = _engine(_rag_yes("post-analysis ERP interpretation evidence"))
    pre_rag = _step(1, "rag_retrieve", ObservationStatus.SUCCESS)
    analysis = _step(2, "analyze_erp", ObservationStatus.SUCCESS)

    decision = await engine._enforce_report_rag_attempt(
        _context(active_literature=True, steps=[pre_rag, analysis]),
        _report_decision(),
    )

    assert decision.action is PlanAction.TOOL
    assert decision.tool_name == "rag_retrieve"
    assert cast(Any, engine).model.calls == [(3, True, [])]


def test_failed_analysis_is_frozen_after_post_analysis_rag() -> None:
    context = _context(
        active_literature=True,
        steps=[
            _step(1, "analyze_erp", ObservationStatus.ERROR),
            _step(2, "rag_retrieve", ObservationStatus.SUCCESS),
        ],
    )

    assert RunEngine._scientific_analysis_frozen(context) == (True, 2)


@pytest.mark.asyncio
async def test_report_boundary_uses_llm_selected_query_instead_of_fixed_result_template() -> None:
    chosen_query = (
        "semantic incongruity in graphical user interfaces N400 direct empirical EEG evidence "
        "and single-participant interpretation limitations"
    )
    engine = _engine(
        _rag_yes(
            chosen_query,
            conditions=["semantic_error", "correct_ui", "invented_condition"],
            components=["N400", "InventedERP"],
        )
    )
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=True,
            steps=_completed_analysis_steps(),
        ),
        _report_decision(),
    )

    assert decision.action is PlanAction.TOOL
    assert decision.tool_name == "rag_retrieve"
    assert decision.tool_input["query"] == chosen_query
    assert decision.tool_input["query_tag"].startswith("llm-")
    assert decision.tool_input["retrieval_strategy"] == "fast"
    assert decision.tool_input["top_k"] == 5
    assert decision.tool_input["focus_conditions"] == ["semantic_error", "correct_ui"]
    assert decision.tool_input["focus_components"] == ["N400"]
    assert cast(Any, engine).model.calls == [(3, True, [])]


@pytest.mark.asyncio
async def test_failed_first_llm_selected_rag_attempt_satisfies_minimum_gate_when_limit_is_one() -> (
    None
):
    engine = _engine(_rag_yes("N400 semantic violation empirical EEG literature"))
    cast(Any, engine).report_rag_query_limit = 1
    base_context = _context(
        active_literature=True,
        steps=_completed_analysis_steps(),
    )
    first = await engine._enforce_report_rag_attempt(base_context, _report_decision())
    rag_step = _step(4, "rag_retrieve", ObservationStatus.ERROR).model_copy(update={"plan": first})
    context = base_context.model_copy(update={"steps": [*base_context.steps, rag_step]})
    assert (
        await engine._enforce_report_rag_attempt(context, _report_decision()) == _report_decision()
    )


@pytest.mark.asyncio
async def test_llm_can_choose_multiple_queries_then_stop_before_maximum() -> None:
    engine = _engine(
        _rag_yes(
            "N400 semantic incongruity UI direct empirical evidence",
            conditions=["semantic_error", "correct_ui"],
            components=["N400"],
        ),
        _rag_yes(
            "theta oscillations interface error cognitive control EEG evidence",
            conditions=["semantic_error"],
            bands=["theta"],
        ),
        _rag_no(),
    )
    steps = _completed_analysis_steps()

    first = await engine._enforce_report_rag_attempt(
        _context(active_literature=True, steps=steps),
        _report_decision(),
    )
    assert first.tool_name == "rag_retrieve"
    steps.append(
        _step(4, "rag_retrieve", ObservationStatus.SUCCESS).model_copy(update={"plan": first})
    )

    second = await engine._enforce_report_rag_attempt(
        _context(active_literature=True, steps=steps),
        _report_decision(),
    )
    assert second.tool_name == "rag_retrieve"
    assert second.tool_input["query"] != first.tool_input["query"]
    steps.append(
        _step(5, "rag_retrieve", ObservationStatus.SUCCESS).model_copy(update={"plan": second})
    )

    final = await engine._enforce_report_rag_attempt(
        _context(active_literature=True, steps=steps),
        _report_decision(),
    )
    assert final == _report_decision()
    assert cast(Any, engine).model.calls == [
        (3, True, []),
        (2, False, [first.tool_input["query"]]),
        (1, False, [first.tool_input["query"], second.tool_input["query"]]),
    ]


@pytest.mark.asyncio
async def test_llm_can_select_graphrag_for_a_genuine_relation_question() -> None:
    engine = _engine(
        _rag_yes(
            "relation among N400 semantic violation theta control and interface error monitoring",
            strategy="graphrag",
            components=["N400"],
            bands=["theta"],
        )
    )
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=True,
            steps=_completed_analysis_steps(),
        ),
        _report_decision(),
    )
    assert decision.tool_input["retrieval_strategy"] == "graphrag"
    assert decision.tool_input["focus_components"] == ["N400"]
    assert decision.tool_input["focus_frequency_bands"] == ["theta"]


@pytest.mark.asyncio
async def test_non_report_planner_rag_choice_is_not_overridden_or_replanned() -> None:
    original = PlannerDecision(
        reasoning_summary="complex mechanism relation needs GraphRAG",
        action=PlanAction.TOOL,
        tool_name="rag_retrieve",
        tool_input={"query": "N2 theta mechanism relation", "retrieval_strategy": "graphrag"},
    )
    engine = _engine(_rag_yes("unused query"))
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=True,
            steps=_completed_analysis_steps(),
        ),
        original,
    )
    assert decision == original
    assert cast(Any, engine).model.calls == []


@pytest.mark.asyncio
async def test_report_boundary_is_unchanged_when_rag_is_disabled_by_run() -> None:
    original = _report_decision()
    context = _context(
        active_literature=True,
        steps=_completed_analysis_steps(),
    )
    disabled_constraints = context.run.goal.constraints.model_copy(
        update={"evidence_mode": EvidenceMode.DISABLED}
    )
    disabled_goal = context.run.goal.model_copy(update={"constraints": disabled_constraints})
    disabled_run = context.run.model_copy(update={"goal": disabled_goal})
    disabled_context = context.model_copy(update={"run": disabled_run})
    engine = _engine(_rag_yes("unused query"))

    assert await engine._enforce_report_rag_attempt(disabled_context, original) == original
    assert cast(Any, engine).model.calls == []


@pytest.mark.asyncio
async def test_report_boundary_is_unchanged_when_rag_tool_is_not_registered() -> None:
    original = _report_decision()
    engine = _engine(_rag_yes("unused query"))
    cast(Any, engine).registry = SimpleNamespace(get=lambda name: None)

    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=True,
            steps=_completed_analysis_steps(),
        ),
        original,
    )
    assert decision == original
    assert cast(Any, engine).model.calls == []


@pytest.mark.asyncio
async def test_llm_focus_validation_drops_non_analysis_or_invented_ids() -> None:
    chosen_query = "semantic violation N400 interface design empirical EEG literature"
    engine = _engine(
        _rag_yes(
            chosen_query,
            conditions=["semantic_error", "from_read_file"],
            components=["N400", "P999"],
            bands=["theta", "delta"],
        )
    )
    decision = await engine._enforce_report_rag_attempt(
        _context(
            active_literature=True,
            steps=[
                *_completed_analysis_steps(),
                _step(4, "read_file", ObservationStatus.SUCCESS),
            ],
        ),
        _report_decision(),
    )
    assert decision.tool_input["query"] == chosen_query
    assert decision.tool_input["focus_conditions"] == ["semantic_error"]
    assert decision.tool_input["focus_components"] == ["N400"]
    assert decision.tool_input["focus_frequency_bands"] == ["theta"]


@pytest.mark.asyncio
async def test_rag_integration_does_not_bypass_existing_report_completion_gaps() -> None:
    class CompletionRepository:
        async def list_uploaded_files(self, run_id: str) -> list[SimpleNamespace]:
            del run_id
            return [
                SimpleNamespace(original_name="subject.set"),
                SimpleNamespace(original_name="stats.csv"),
            ]

        async def list_artifacts(self, run_id: str) -> list[SimpleNamespace]:
            del run_id
            # This marks the Run as analytical without satisfying the immutable
            # ERP/TFR result or final-bundle requirements.
            return [SimpleNamespace(relative_path="artifacts/erp_intermediate.json")]

        async def list_active_skills(self, run_id: str) -> list[str]:
            del run_id
            return []

        async def list_dataset_versions(self, run_id: str) -> list[SimpleNamespace]:
            del run_id
            return []

    engine = object.__new__(RunEngine)
    unsafe = cast(Any, engine)
    unsafe.repository = CompletionRepository()
    unsafe.skills = SimpleNamespace(
        specs=lambda: [SimpleNamespace(name="markdown-report-authoring")]
    )
    unsafe.registry = SimpleNamespace(get=lambda name: None)

    gaps = await engine._completion_gaps("run_raggate")

    assert "A Markdown report artifact is required" in gaps
    assert "Activate the markdown-report-authoring skill" in gaps
    assert "A MATLAB/EEGLAB dataset summary is required for raw EEG input" in gaps
    assert "Parsed statistical evidence is required for result-table input" in gaps
    assert "ERP result artifact is required for an epoched EEG workflow" in gaps
    assert "TFR result artifact is required for an epoched EEG workflow" in gaps
    assert {
        "Final analysis bundle artifact is required: report_bindings.json",
        "Final analysis bundle artifact is required: manifest.json",
        "Final analysis bundle artifact is required: provenance.json",
    } <= set(gaps)


@pytest.mark.asyncio
async def test_engine_completion_gaps_include_registered_post_analysis_rag_gate(
    tmp_path: Any,
) -> None:
    run = _run()
    steps = [_step(1, "analyze_erp", ObservationStatus.SUCCESS)]

    class RagCompletionRepository:
        async def list_uploaded_files(self, run_id: str) -> list[Any]:
            del run_id
            return []

        async def list_artifacts(self, run_id: str) -> list[Any]:
            del run_id
            return [
                SimpleNamespace(
                    relative_path="artifacts/erp_demo_result.json",
                    created_by_step="step_1",
                )
            ]

        async def list_active_skills(self, run_id: str) -> list[str]:
            del run_id
            return ["markdown-report-authoring"]

        async def list_dataset_versions(self, run_id: str) -> list[Any]:
            del run_id
            return []

        async def get_run(self, run_id: str) -> RunRecord:
            del run_id
            return run

        async def list_steps(self, run_id: str) -> list[AgentStep]:
            del run_id
            return steps

    engine = object.__new__(RunEngine)
    unsafe = cast(Any, engine)
    unsafe.repository = RagCompletionRepository()
    unsafe.skills = SimpleNamespace(
        specs=lambda: [SimpleNamespace(name="markdown-report-authoring")]
    )
    unsafe.registry = SimpleNamespace(get=lambda name: object() if name == "rag_retrieve" else None)
    from eeg_agent.workspace import WorkspaceManager

    unsafe.workspace = WorkspaceManager(tmp_path / "runs")
    unsafe.workspace.ensure_run(run.run_id)

    gaps = await engine._completion_gaps(run.run_id)
    assert "A post-analysis RAG retrieval attempt is required before report completion" in gaps


@pytest.mark.asyncio
async def test_acceptance_treats_post_analysis_executor_rag_failure_as_nonblocking(
    tmp_path: Any,
) -> None:
    from eeg_agent.workspace import WorkspaceManager

    run = _run()
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    steps = [
        _step(1, "analyze_erp", ObservationStatus.SUCCESS),
        _step(2, "rag_retrieve", ObservationStatus.ERROR),
    ]
    artifacts = [
        SimpleNamespace(
            relative_path="artifacts/erp_demo_result.json",
            created_by_step="step_1",
        )
    ]

    gaps = await conditional_rag_completion_gaps(
        run=run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
        steps=steps,
    )

    assert gaps == []


@pytest.mark.asyncio
async def test_acceptance_uses_latest_successful_versioned_bundle_bindings(
    tmp_path: Any,
) -> None:
    from eeg_agent.workspace import WorkspaceManager

    run = _run()
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    rag_path = "artifacts/rag_evidence_step_2.json"
    old_bindings_path = "artifacts/report_bindings.json"
    new_bindings_path = "artifacts/report_bindings_step_4.json"
    citation_id = "cit_corrected"

    def write(relative_path: str, payload: dict[str, Any]) -> None:
        path = workspace.resolve_relative(run.run_id, relative_path)
        path.write_text(json.dumps(payload), encoding="utf-8")

    write(
        rag_path,
        {
            "rag_status": "ready",
            "citations": [{"citation_id": citation_id}],
        },
    )
    write(
        old_bindings_path,
        {
            "claims": [
                {
                    "literature_evidence": [{"path": rag_path}],
                    "citation_ids": [],
                }
            ]
        },
    )
    write(
        new_bindings_path,
        {
            "claims": [
                {
                    "literature_evidence": [{"path": rag_path}],
                    "citation_ids": [citation_id],
                }
            ]
        },
    )

    rag_step = _step(2, "rag_retrieve", ObservationStatus.SUCCESS)
    first_bundle = _step(3, "assemble_analysis_bundle", ObservationStatus.SUCCESS)
    assert first_bundle.observation is not None
    first_bundle = first_bundle.model_copy(
        update={
            "observation": first_bundle.observation.model_copy(
                update={"content": {"result": {"bindings": old_bindings_path}}}
            )
        }
    )
    corrected_bundle = _step(4, "assemble_analysis_bundle", ObservationStatus.SUCCESS)
    assert corrected_bundle.observation is not None
    corrected_bundle = corrected_bundle.model_copy(
        update={
            "observation": corrected_bundle.observation.model_copy(
                update={"content": {"result": {"bindings": new_bindings_path}}}
            )
        }
    )
    steps = [
        _step(1, "analyze_erp", ObservationStatus.SUCCESS),
        rag_step,
        first_bundle,
        corrected_bundle,
    ]
    artifacts = [
        SimpleNamespace(relative_path=rag_path, created_by_step=rag_step.step_id),
        SimpleNamespace(relative_path=old_bindings_path, created_by_step=first_bundle.step_id),
        SimpleNamespace(relative_path=new_bindings_path, created_by_step=corrected_bundle.step_id),
    ]

    gaps = await conditional_rag_completion_gaps(
        run=run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
        steps=steps,
    )

    assert gaps == []


@pytest.mark.asyncio
async def test_three_identical_finish_gaps_are_detected() -> None:
    gap = "A literature-backed report claim is missing citation_ids"
    steps = []
    for sequence in range(1, 4):
        step = _step(sequence, "unused", ObservationStatus.SUCCESS)
        step = step.model_copy(
            update={
                "plan": PlannerDecision(
                    reasoning_summary="finish",
                    action=PlanAction.FINISH,
                    final_response="done",
                ),
                "observation": None,
                "verification": VerificationDecision(
                    status=VerificationStatus.CONTINUE,
                    reasoning_summary="completion gap remains",
                    missing_requirements=[gap],
                ),
            }
        )
        steps.append(step)

    class Repo:
        async def list_steps(self, run_id: str) -> list[AgentStep]:
            del run_id
            return steps

    engine = object.__new__(RunEngine)
    cast(Any, engine).repository = Repo()

    assert await engine._repeated_completion_gap_message("run_raggate") == gap


@pytest.mark.asyncio
async def test_engine_persists_outer_rag_tool_failure_before_verification(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eeg_agent.permissions import PermissionCheck, PermissionCheckKind
    from eeg_agent.workspace import WorkspaceManager

    run = _run()
    step = _step(2, "rag_retrieve", ObservationStatus.ERROR)
    step = step.model_copy(update={"observation": None})
    failed_observation = Observation(
        status=ObservationStatus.ERROR,
        error_code="tool_timeout",
        message="Tool exceeded 125 seconds",
    )
    captured: dict[str, Any] = {}

    class Repo:
        async def get_run(self, run_id: str) -> RunRecord:
            assert run_id == run.run_id
            return run

    class Permissions:
        async def check(self, **kwargs: Any) -> PermissionCheck:
            del kwargs
            return PermissionCheck(PermissionCheckKind.ALLOW)

    class Executor:
        async def execute(
            self, tool_name: str, raw_input: dict[str, Any], context: Any
        ) -> Observation:
            captured["executor"] = (tool_name, raw_input, context.step_id)
            return failed_observation

    async def persist(**kwargs: Any) -> str:
        captured["persist"] = kwargs
        return "artifacts/rag_evidence_step_2.json"

    async def verify_and_route(actual_step: AgentStep, observation: Observation) -> bool:
        captured["verify"] = (actual_step.step_id, observation.error_code)
        return False

    monkeypatch.setattr("eeg_agent.runtime.engine.persist_rag_executor_failure", persist)
    engine = object.__new__(RunEngine)
    unsafe = cast(Any, engine)
    unsafe.repository = Repo()
    unsafe.workspace = WorkspaceManager(tmp_path / "runs")
    unsafe.registry = SimpleNamespace(
        get=lambda name: SimpleNamespace(spec=SimpleNamespace(include_defaults_in_permission=False))
    )
    unsafe.permissions = Permissions()
    unsafe.executor = Executor()
    unsafe._verify_and_route = verify_and_route
    unsafe._logger = logging.getLogger("test.rag.outer.failure")

    should_continue = await engine._execute_planned_tool(step)

    assert should_continue is False
    assert captured["executor"][0] == "rag_retrieve"
    assert captured["persist"]["tool_name"] == "rag_retrieve"
    assert captured["persist"]["observation"] is failed_observation
    assert captured["verify"] == ("step_2", "tool_timeout")
