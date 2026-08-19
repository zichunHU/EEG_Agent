"""Shared scientific-analysis and literature-phase contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eeg_agent.domain import EvidenceMode, ObservationStatus

from .policy import needs_literature_evidence

ANALYSIS_TOOLS = frozenset({"analyze_behavior", "analyze_erp", "analyze_tfr"})
RAG_TOOLS = frozenset({"rag_retrieve", "verify_claim"})
_VALID_NONBLOCKING_RAG_ERRORS = frozenset({"tool_timeout", "rag_unavailable"})


@dataclass(frozen=True, slots=True)
class ScientificAnalysisPhase:
    latest_terminal_sequence: int | None
    successful_tools: frozenset[str]
    failed_tools: frozenset[str]
    not_run_tools: frozenset[str]

    @property
    def has_ended(self) -> bool:
        return self.latest_terminal_sequence is not None


@dataclass(frozen=True, slots=True)
class LiteratureRequirements:
    literature_required: bool
    post_analysis_literature_required: bool


@dataclass(frozen=True, slots=True)
class RagBudget:
    retrieval_attempts: int
    verification_attempts: int
    post_analysis_retrieval_attempts: int
    remaining_total: int
    remaining_report: int


def scientific_analysis_phase(steps: list[Any]) -> ScientificAnalysisPhase:
    latest_status: dict[str, tuple[int, Any]] = {}
    latest: int | None = None
    for step in steps:
        tool_name = str(getattr(getattr(step, "plan", None), "tool_name", "") or "")
        observation = getattr(step, "observation", None)
        if tool_name not in ANALYSIS_TOOLS or observation is None:
            continue
        sequence = int(getattr(step, "sequence", 0))
        latest = sequence if latest is None else max(latest, sequence)
        if tool_name not in latest_status or sequence >= latest_status[tool_name][0]:
            latest_status[tool_name] = (sequence, getattr(observation, "status", None))
    successful = {
        tool for tool, (_, status) in latest_status.items() if status is ObservationStatus.SUCCESS
    }
    failed = set(latest_status) - successful
    return ScientificAnalysisPhase(
        latest_terminal_sequence=latest,
        successful_tools=frozenset(successful),
        failed_tools=frozenset(failed),
        not_run_tools=ANALYSIS_TOOLS - successful - failed,
    )


def post_analysis_rag_steps(steps: list[Any], *, tool_name: str | None = None) -> list[Any]:
    phase = scientific_analysis_phase(steps)
    if phase.latest_terminal_sequence is None:
        return []
    return [
        step
        for step in steps
        if getattr(getattr(step, "plan", None), "tool_name", None) in RAG_TOOLS
        and (tool_name is None or getattr(step.plan, "tool_name", None) == tool_name)
        and int(getattr(step, "sequence", 0)) > phase.latest_terminal_sequence
    ]


def literature_requirements(*, run: Any, steps: list[Any]) -> LiteratureRequirements:
    mode = run.goal.constraints.evidence_mode
    if mode is EvidenceMode.DISABLED:
        return LiteratureRequirements(False, False)
    phase = scientific_analysis_phase(steps)
    return LiteratureRequirements(
        literature_required=needs_literature_evidence(run.goal.goal, mode),
        post_analysis_literature_required=phase.has_ended,
    )


def valid_nonblocking_rag_failure(step: Any) -> bool:
    observation = getattr(step, "observation", None)
    if observation is None or observation.status is ObservationStatus.SUCCESS:
        return False
    return str(observation.error_code or "") in _VALID_NONBLOCKING_RAG_ERRORS


def rag_budget(
    steps: list[Any],
    *,
    max_total: int,
    max_report: int,
    exclude_step_id: str | None = None,
) -> RagBudget:
    relevant = [step for step in steps if str(getattr(step, "step_id", "")) != exclude_step_id]
    retrievals = sum(
        getattr(getattr(step, "plan", None), "tool_name", None) == "rag_retrieve"
        for step in relevant
    )
    verifications = sum(
        getattr(getattr(step, "plan", None), "tool_name", None) == "verify_claim"
        for step in relevant
    )
    post_retrievals = len(post_analysis_rag_steps(relevant, tool_name="rag_retrieve"))
    total = retrievals + verifications
    return RagBudget(
        retrieval_attempts=retrievals,
        verification_attempts=verifications,
        post_analysis_retrieval_attempts=post_retrievals,
        remaining_total=max(0, max_total - total),
        remaining_report=max(0, min(max_report - post_retrievals, max_total - total)),
    )
