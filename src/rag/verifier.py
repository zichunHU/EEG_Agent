"""Citation binding and OBSERVED/LITERATURE/INTERPRETATION claim verification."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

from rag.models import (
    Citation,
    ClaimCheckResult,
    ClaimStatus,
    ClaimType,
    ConditionMatch,
    ErrorCode,
    EvidenceAssertion,
    EvidenceBundle,
    QueryGraphPlan,
    ObservedCheck,
    Passage,
    RunAnalysisContext,
    SourceDocument,
)

_OPPOSITE_DIRECTION = {
    "increased": "decreased",
    "decreased": "increased",
    "earlier": "later",
    "later": "earlier",
    "stronger": "weaker",
    "weaker": "stronger",
    "positive": "negative",
    "negative": "positive",
}
_DIRECTION_TERMS = {
    "increased": ("increased", "higher", "larger", "enhanced"),
    "decreased": ("decreased", "lower", "smaller", "reduced"),
    "earlier": ("earlier", "shorter latency"),
    "later": ("later", "longer latency", "delayed"),
    "stronger": ("stronger", "greater connectivity"),
    "weaker": ("weaker", "reduced connectivity"),
    "positive": ("positive", "positively"),
    "negative": ("negative", "negatively"),
}
_CAUSAL_TERMS = re.compile(r"\b(causes?|leads? to|results? in|drives?|导致|引起|造成)\b", re.I)


def _term_set(text: str) -> set[str]:
    return {term.casefold() for term in re.findall(r"[\w-]+", text) if len(term) > 2}


def _overlap(left: str, right: str) -> float:
    left_terms = _term_set(left)
    if not left_terms:
        return 0.0
    return len(left_terms & _term_set(right)) / len(left_terms)


class EvidenceVerifier:
    """Verify evidence boundaries without promoting current-run observations into literature."""

    def build_citations(
        self,
        passages: Sequence[Passage],
        sources: dict[str, SourceDocument],
    ) -> list[Citation]:
        citations: list[Citation] = []
        for passage in passages:
            source = sources.get(passage.source_id)
            if not source:
                continue
            warnings: list[str] = []
            if source.doi:
                locator = f"doi:{source.doi}"
            elif source.canonical_url:
                locator = source.canonical_url
            else:
                locator = f"{source.source_id}:{passage.section_title or passage.passage_id}"
            if passage.page_start is None:
                warnings.append("PAGE_LOCATION_UNAVAILABLE")
            citation_material = f"{source.source_id}:{passage.passage_id}:{locator}"
            citations.append(
                Citation(
                    citation_id=(
                        "cit_"
                        + hashlib.sha256(citation_material.encode()).hexdigest()[:24]
                    ),
                    source_id=source.source_id,
                    passage_id=passage.passage_id,
                    title=source.title,
                    locator=locator,
                    doi=source.doi,
                    canonical_url=source.canonical_url,
                    page_start=passage.page_start,
                    page_end=passage.page_end,
                    section_title=passage.section_title,
                    complete=True,
                    warnings=warnings,
                )
            )
        return citations

    def match_conditions(
        self,
        assertions: Sequence[EvidenceAssertion],
        run_context: RunAnalysisContext | None,
        query_plan: QueryGraphPlan | None = None,
    ) -> ConditionMatch:
        """Compare retrieved qualifiers with either run context or query intent.

        CLI queries often have no RunAnalysisContext. In that case the deterministic
        query plan is still sufficient to assess paradigm and population mismatch
        instead of returning an uninformative all-not_assessed result.
        """

        details: list[str] = []
        expected_paradigm = (
            list(
                dict.fromkeys(
                    [
                        run_context.paradigm,
                        *run_context.paradigm_aliases,
                    ]
                )
            )
            if run_context and run_context.paradigm
            else [query_plan.paradigm]
            if query_plan and query_plan.paradigm
            else []
        )
        if run_context:
            focused_conditions = run_context.focus_conditions or run_context.conditions
            expected_conditions = list(focused_conditions)
            for condition in focused_conditions:
                expected_conditions.extend(run_context.condition_aliases.get(condition, []))
            expected_conditions = list(dict.fromkeys(expected_conditions))
        else:
            expected_conditions = list(query_plan.conditions) if query_plan else []
        expected_time_windows = (
            list(run_context.time_windows)
            if run_context
            else [query_plan.time_window]
            if query_plan and query_plan.time_window
            else []
        )
        expected_electrodes = (
            list(run_context.electrodes_or_rois)
            if run_context
            else [query_plan.electrode_or_roi]
            if query_plan and query_plan.electrode_or_roi
            else []
        )
        expected_measurements = (
            [str(run_context.erp_results.get("measurement"))]
            if run_context and run_context.erp_results.get("measurement")
            else [query_plan.measurement]
            if query_plan and query_plan.measurement
            else []
        )
        expected_population = (
            [query_plan.population]
            if query_plan and query_plan.population
            else []
        )

        paradigm = self._field_match(
            [item.paradigm for item in assertions],
            expected_paradigm,
            "paradigm",
            details,
        )
        conditions = self._field_match(
            [item.condition_comparison for item in assertions],
            expected_conditions,
            "conditions",
            details,
        )
        time_window = self._field_match(
            [item.time_window for item in assertions],
            expected_time_windows,
            "time_window",
            details,
        )
        electrode = self._field_match(
            [item.electrode_or_roi for item in assertions],
            expected_electrodes,
            "electrode_or_roi",
            details,
        )
        measurement = self._field_match(
            [item.measurement for item in assertions],
            expected_measurements,
            "measurement",
            details,
        )
        population = self._field_match(
            [item.population for item in assertions],
            expected_population,
            "population",
            details,
        )
        assessed = [
            paradigm,
            conditions,
            time_window,
            electrode,
            measurement,
            population,
        ]
        comparable = [value for value in assessed if value != "not_assessed"]
        if not comparable:
            overall = "not_assessed"
        elif all(value == "matched" for value in comparable):
            overall = "matched"
        elif any(value == "mismatch" for value in comparable):
            overall = "mismatch"
        else:
            overall = "partial"
        return ConditionMatch(
            overall=overall,
            paradigm=paradigm,
            conditions=conditions,
            time_window=time_window,
            electrode_or_roi=electrode,
            measurement=measurement,
            population=population,
            details=details,
        )

    @staticmethod
    def _field_match(
        evidence_values: Sequence[str | None],
        context_values: Sequence[str],
        field: str,
        details: list[str],
    ) -> str:
        evidence = [value.casefold() for value in evidence_values if value]
        context = [value.casefold() for value in context_values if value]
        if not context:
            return "not_assessed"
        if not evidence:
            details.append(f"{field}: literature qualifier unavailable")
            return "partial"
        if any(
            left in right or right in left
            for left in evidence
            for right in context
        ):
            return "matched"
        details.append(f"{field}: run context does not match retrieved literature")
        return "mismatch"

    def verify(
        self,
        *,
        operation_id: str,
        claim: str,
        claim_type: ClaimType,
        bundle: EvidenceBundle,
        run_context: RunAnalysisContext | None,
    ) -> ClaimCheckResult:
        observed_checks: list[ObservedCheck] = []
        warnings = list(bundle.warnings)
        condition_mismatches = [
            detail
            for detail in bundle.condition_match.details
            if "does not match" in detail or "unavailable" in detail
        ]
        if claim_type in {ClaimType.OBSERVED, ClaimType.INTERPRETATION}:
            observed_checks = self._check_observed(claim, run_context)
            if run_context is None:
                warnings.append(ErrorCode.CONTEXT_INVALID.value)

        support, contradiction = self._classify_literature(claim, bundle.assertions)
        if _CAUSAL_TERMS.search(claim) and support:
            if not any(assertion.predicate in {"predicts"} for assertion in support):
                warnings.append("CORRELATION_CAUSALITY_RISK")

        status = self._status(
            claim_type,
            observed_checks,
            support,
            contradiction,
            condition_mismatches,
            run_context,
        )
        revision = self._recommended_revision(status, claim, condition_mismatches, warnings)
        citation_ids = {assertion.passage_id for assertion in support + contradiction}
        citations = [
            citation for citation in bundle.citations if citation.passage_id in citation_ids
        ]
        if support and len({item.passage_id for item in support}) > len(citations):
            warnings.append(ErrorCode.CITATION_INCOMPLETE.value)
        return ClaimCheckResult(
            operation_id=operation_id,
            claim=claim,
            claim_type=claim_type,
            status=status,
            observed_checks=observed_checks,
            literature_support=support,
            contradictory_evidence=contradiction,
            condition_mismatches=condition_mismatches,
            citations=citations,
            warnings=list(dict.fromkeys(warnings)),
            recommended_revision=revision,
        )

    def _check_observed(
        self,
        claim: str,
        run_context: RunAnalysisContext | None,
    ) -> list[ObservedCheck]:
        if run_context is None:
            return [
                ObservedCheck(
                    field="run_context",
                    status="missing",
                    detail="Current-run evidence is required for OBSERVED or INTERPRETATION claims",
                )
            ]
        serialized = json.dumps(run_context.model_dump(mode="json"), ensure_ascii=False).casefold()
        claim_terms = _term_set(claim)
        matched = [term for term in claim_terms if term in serialized]
        checks = [
            ObservedCheck(
                field="run_id",
                status="matched",
                detail=f"Checked against run {run_context.run_id}",
            )
        ]
        numeric_tokens = re.findall(r"(?<!\w)-?\d+(?:\.\d+)?%?", claim)
        for token in numeric_tokens:
            status = "matched" if token.casefold() in serialized else "mismatch"
            checks.append(
                ObservedCheck(
                    field="numeric_value",
                    status=status,
                    detail=(
                        f"Claim value {token} "
                        f"{'was' if status == 'matched' else 'was not'} found in run context"
                    ),
                )
            )
        checks.append(
            ObservedCheck(
                field="semantic_terms",
                status="matched" if matched else "partial",
                detail=f"Matched {len(matched)} claim terms to structured run context",
            )
        )
        return checks

    def _classify_literature(
        self,
        claim: str,
        assertions: Sequence[EvidenceAssertion],
    ) -> tuple[list[EvidenceAssertion], list[EvidenceAssertion]]:
        claim_direction = self._direction_in_text(claim)
        scored: list[tuple[float, EvidenceAssertion]] = []
        contradicted: list[tuple[float, EvidenceAssertion]] = []
        for assertion in assertions:
            assertion_text = " ".join(
                [
                    assertion.subject,
                    assertion.predicate,
                    assertion.object,
                    assertion.evidence_text,
                ]
            )
            score = _overlap(claim, assertion_text)
            if score < 0.12:
                continue
            if (
                claim_direction
                and assertion.direction
                and _OPPOSITE_DIRECTION.get(claim_direction) == assertion.direction
            ):
                contradicted.append((score, assertion))
            else:
                scored.append((score, assertion))
        support = [
            item
            for _, item in sorted(
                scored,
                key=lambda row: (-row[0], row[1].assertion_id),
            )[:5]
        ]
        contradiction = [
            item
            for _, item in sorted(contradicted, key=lambda row: (-row[0], row[1].assertion_id))[:5]
        ]
        return support, contradiction

    @staticmethod
    def _direction_in_text(text: str) -> str | None:
        folded = text.casefold()
        for direction, terms in _DIRECTION_TERMS.items():
            if any(term in folded for term in terms):
                return direction
        return None

    @staticmethod
    def _status(
        claim_type: ClaimType,
        observed_checks: Sequence[ObservedCheck],
        support: Sequence[EvidenceAssertion],
        contradiction: Sequence[EvidenceAssertion],
        mismatches: Sequence[str],
        run_context: RunAnalysisContext | None,
    ) -> ClaimStatus:
        if claim_type is ClaimType.OBSERVED:
            if run_context is None:
                return ClaimStatus.INSUFFICIENT_CONTEXT
            if any(check.status == "mismatch" for check in observed_checks):
                return ClaimStatus.CONTRADICTED
            if any(check.status == "partial" for check in observed_checks):
                return ClaimStatus.PARTIALLY_SUPPORTED
            return ClaimStatus.SUPPORTED
        if contradiction and not support:
            return ClaimStatus.CONTRADICTED
        if not support:
            return ClaimStatus.UNSUPPORTED if not contradiction else ClaimStatus.CONTRADICTED
        if claim_type is ClaimType.INTERPRETATION and run_context is None:
            return ClaimStatus.INSUFFICIENT_CONTEXT
        if (
            contradiction
            or mismatches
            or any(check.status != "matched" for check in observed_checks)
        ):
            return ClaimStatus.PARTIALLY_SUPPORTED
        return ClaimStatus.SUPPORTED

    @staticmethod
    def _recommended_revision(
        status: ClaimStatus,
        claim: str,
        mismatches: Sequence[str],
        warnings: Sequence[str],
    ) -> str | None:
        if status is ClaimStatus.SUPPORTED:
            return None
        if status is ClaimStatus.INSUFFICIENT_CONTEXT:
            return (
                "Add the current run results and relevant paradigm, condition, "
                "time-window, and ROI context."
            )
        if status is ClaimStatus.CONTRADICTED:
            return (
                "Revise the direction or strength of the claim and explicitly "
                "acknowledge contradictory evidence."
            )
        qualifiers = "; ".join(mismatches[:3])
        if "CORRELATION_CAUSALITY_RISK" in warnings:
            return (
                "Replace causal language with association language and state the "
                "applicable conditions."
            )
        if qualifiers:
            return f"Qualify the claim because condition matching is incomplete: {qualifiers}."
        return (
            "Use cautious language (for example, 'may' or 'is consistent with') "
            f"and attach citations to: {claim}"
        )
