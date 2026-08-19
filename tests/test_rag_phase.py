"""Shared scientific-analysis and RAG phase contract tests."""

from __future__ import annotations

from types import SimpleNamespace

from eeg_agent.domain import EvidenceMode, Observation, ObservationStatus, RunConstraints, RunGoal
from rag.integration.phase import (
    literature_requirements,
    post_analysis_rag_steps,
    rag_budget,
    scientific_analysis_phase,
    valid_nonblocking_rag_failure,
)


def _step(
    sequence: int, tool: str, status: ObservationStatus, error: str | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        step_id=f"step_{sequence}",
        sequence=sequence,
        plan=SimpleNamespace(tool_name=tool),
        observation=Observation(status=status, error_code=error),
    )


def _run(goal: str, mode: EvidenceMode = EvidenceMode.AUTO) -> SimpleNamespace:
    return SimpleNamespace(goal=RunGoal(goal=goal, constraints=RunConstraints(evidence_mode=mode)))


def test_phase_uses_latest_terminal_analysis_and_classifies_rag_by_sequence() -> None:
    steps = [
        _step(1, "rag_retrieve", ObservationStatus.SUCCESS),
        _step(2, "analyze_erp", ObservationStatus.SUCCESS),
        _step(3, "analyze_tfr", ObservationStatus.ERROR, "tool_execution_error"),
        _step(4, "rag_retrieve", ObservationStatus.SUCCESS),
    ]

    phase = scientific_analysis_phase(steps)

    assert phase.latest_terminal_sequence == 3
    assert phase.successful_tools == {"analyze_erp"}
    assert phase.failed_tools == {"analyze_tfr"}
    assert phase.not_run_tools == {"analyze_behavior"}
    assert [step.step_id for step in post_analysis_rag_steps(steps)] == ["step_4"]


def test_literature_requirements_separate_goal_evidence_from_post_analysis_evidence() -> None:
    interpretive = literature_requirements(
        run=_run("Interpret EEG N400 using literature evidence"),
        steps=[],
    )
    operational_analysis = literature_requirements(
        run=_run("生成分析报告"),
        steps=[_step(1, "analyze_erp", ObservationStatus.ERROR, "tool_execution_error")],
    )

    assert interpretive.literature_required
    assert not interpretive.post_analysis_literature_required
    assert not operational_analysis.literature_required
    assert operational_analysis.post_analysis_literature_required


def test_rag_failure_classification_rejects_contract_and_permission_errors() -> None:
    assert valid_nonblocking_rag_failure(
        _step(1, "rag_retrieve", ObservationStatus.ERROR, "tool_timeout")
    )
    assert valid_nonblocking_rag_failure(
        _step(1, "rag_retrieve", ObservationStatus.ERROR, "rag_unavailable")
    )
    assert not valid_nonblocking_rag_failure(
        _step(1, "rag_retrieve", ObservationStatus.ERROR, "invalid_tool_input")
    )
    assert not valid_nonblocking_rag_failure(
        _step(1, "rag_retrieve", ObservationStatus.ERROR, "permission_denied")
    )


def test_rag_budget_shares_total_and_counts_only_post_analysis_report_calls() -> None:
    steps = [
        _step(1, "rag_retrieve", ObservationStatus.SUCCESS),
        _step(2, "analyze_erp", ObservationStatus.SUCCESS),
        _step(3, "verify_claim", ObservationStatus.SUCCESS),
        _step(4, "rag_retrieve", ObservationStatus.SUCCESS),
    ]

    budget = rag_budget(steps, max_total=5, max_report=3)

    assert budget.retrieval_attempts == 2
    assert budget.verification_attempts == 1
    assert budget.post_analysis_retrieval_attempts == 1
    assert budget.remaining_total == 2
    assert budget.remaining_report == 2
