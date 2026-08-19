"""Harness tools exposing read-only retrieval and claim verification."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.domain import EvidenceMode, Observation, ObservationStatus, PermissionLevel, ToolSpec
from eeg_agent.tools.base import ToolContext
from rag.models import ClaimCheckResult, EvidenceBundle, RetrievalFilters

from .client import RagClient
from .context import build_run_analysis_context
from .phase import rag_budget
from .projections import (
    citation_source_key,
    compact_claim_check,
    compact_evidence_bundle,
    dedupe_citations_by_source,
)

RAG_SKILL_NAME = "literature-evidence"
RAG_TOOL_NAMES = frozenset({"rag_retrieve", "verify_claim"})


class RagFeatureDisabled(RuntimeError):
    """Raised when a stale RAG tool instance is invoked after the global switch is off."""


def _require_rag_enabled(enabled: Callable[[], bool]) -> None:
    if not enabled():
        raise RagFeatureDisabled("RAG feature is disabled by the runtime switch.")


class RagRetrieveInput(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=6, ge=1, le=12)
    filters: RetrievalFilters | None = None
    retrieval_strategy: Literal["fast", "graphrag"] = "fast"
    # Runtime-only focus metadata. It narrows RunAnalysisContext for a focused
    # result query but is never sent as an unsupported sidecar filter.
    query_tag: str | None = Field(default=None, max_length=160)
    focus_conditions: list[str] = Field(default_factory=list, max_length=6)
    focus_components: list[str] = Field(default_factory=list, max_length=6)
    focus_frequency_bands: list[str] = Field(default_factory=list, max_length=6)


class RagRetrieveOutput(BaseModel):
    contract_version: str
    rag_status: Literal["ready", "partial", "not_ready"]
    operation_id: str
    query: str
    normalized_query: str
    route: str
    retrieval_strategy: Literal["fast", "graphrag"] = "fast"
    query_tag: str | None = None
    evidence_count: int = Field(ge=0)
    citation_count: int = Field(ge=0)
    evidence: list[dict[str, Any]]
    graph_relations: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    condition_match: dict[str, Any]
    warnings: list[str]
    degraded_components: list[str]
    aspect_coverage: dict[str, float]
    index_versions: dict[str, str]
    timings: dict[str, float]
    evidence_artifact_path: str
    raw_evidence_artifact_path: str | None = None
    guardrail: str


class VerifyClaimInput(BaseModel):
    claim: str = Field(min_length=1, max_length=10_000)
    claim_type: Literal["OBSERVED", "LITERATURE", "INTERPRETATION"] = "INTERPRETATION"
    filters: RetrievalFilters | None = None


class VerifyClaimOutput(BaseModel):
    contract_version: str
    operation_id: str
    claim: str
    claim_type: str
    claim_status: str
    observed_checks: list[dict[str, Any]]
    literature_support_count: int = Field(ge=0)
    contradictory_evidence_count: int = Field(ge=0)
    condition_mismatches: list[str]
    citations: list[dict[str, Any]]
    warnings: list[str]
    recommended_revision: str | None = None
    verification_artifact_path: str
    guardrail: str


def _safe_step_token(step_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", step_id)[:120]


async def _write_json_artifact(
    *,
    context: ToolContext,
    name: str,
    payload: dict[str, Any],
    description: str,
    artifact_type: str = "rag_evidence",
) -> str:
    staging = context.workspace.staging_path(
        context.run_id,
        f"rag-{_safe_step_token(context.step_id)}",
    )
    await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=True)
    source = staging / name
    temporary = source.with_suffix(source.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    await asyncio.to_thread(temporary.write_text, text, encoding="utf-8")
    await asyncio.to_thread(temporary.replace, source)
    published = await ArtifactPublisher(context.repository, context.workspace).publish(
        run_id=context.run_id,
        step_id=context.step_id,
        entries=[
            ArtifactPublication(
                source=source,
                name=name,
                artifact_type=artifact_type,
                description=description,
            )
        ],
    )
    return published[0].relative_path


async def _prior_rag_attempt_count(context: ToolContext) -> int:
    """Count prior RAG tool invocations, regardless of success or failure.

    The requested maximum is a call-attempt budget, not a successful-evidence
    budget.  Once the budget is exhausted, the tools return a structured
    non-blocking result instead of raising and turning report generation into a
    failure.
    """

    budget = rag_budget(
        await context.repository.list_steps(context.run_id),
        max_total=10**9,
        max_report=10**9,
        exclude_step_id=context.step_id,
    )
    return budget.retrieval_attempts + budget.verification_attempts


def _bounded_reason(reason: Any, *, limit: int = 1200) -> str:
    text = " ".join(str(reason or "unknown RAG failure").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _bounded_evidence_text(value: Any, *, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _report_evidence_excerpts(
    bundle: dict[str, Any], citations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Project a small, cited subset of passages into the report-safe artifact."""

    by_passage = {
        str(item.get("passage_id")): item
        for item in citations
        if item.get("passage_id") and item.get("citation_id")
    }
    by_source = {
        str(item.get("source_id")): item
        for item in citations
        if item.get("source_id") and item.get("citation_id")
    }
    passages = bundle.get("passages", [])
    if not isinstance(passages, list):
        return []

    excerpts: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for passage in passages:
        if not isinstance(passage, dict):
            continue
        passage_id = str(passage.get("passage_id") or "")
        source_id = str(passage.get("source_id") or "")
        citation = by_passage.get(passage_id) or by_source.get(source_id)
        excerpt = _bounded_evidence_text(passage.get("text"), limit=700)
        if citation is None or not excerpt:
            continue
        source_key = citation_source_key(citation)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        excerpts.append(
            {
                "citation_id": citation["citation_id"],
                "source_id": citation.get("source_id"),
                "passage_id": passage.get("passage_id"),
                "title": _bounded_evidence_text(citation.get("title"), limit=300),
                "excerpt": excerpt,
                "section_title": _bounded_evidence_text(passage.get("section_title"), limit=200),
                "locator": _bounded_evidence_text(
                    passage.get("source_location") or citation.get("locator"), limit=200
                ),
                "evidence_role": _bounded_evidence_text(passage.get("evidence_role"), limit=80),
            }
        )
        if len(excerpts) == 3:
            break
    return excerpts


def _report_projection(bundle: dict[str, Any], *, strategy: str) -> dict[str, Any]:
    """Create a bounded, cited report projection while preserving raw isolation.

    ``assemble_analysis_bundle`` already knows how to audit ``rag_evidence_*``
    artifacts. Full passages/assertions remain excluded. At most three cited,
    length-bounded excerpts are projected for a concise deterministic report,
    while the complete immutable bundle remains in ``rag_raw_evidence_*``.
    """

    citations = dedupe_citations_by_source(bundle.get("citations", []))
    return {
        "contract_version": bundle.get("contract_version", "1.1"),
        "status": bundle.get("status", "not_ready"),
        "operation_id": bundle.get("operation_id", ""),
        "query": bundle.get("query", ""),
        "normalized_query": bundle.get("normalized_query", ""),
        "route": bundle.get("route", "scientific_evidence"),
        "retrieval_strategy": strategy,
        "passages": [],
        "assertions": [],
        "graph_paths": [],
        "evidence_excerpts": _report_evidence_excerpts(bundle, citations),
        "citations": citations,
        "condition_match": bundle.get("condition_match", {}),
        "warnings": bundle.get("warnings", []),
        "degraded_components": bundle.get("degraded_components", []),
        "aspect_coverage": bundle.get("aspect_coverage", {}),
        "index_versions": bundle.get("index_versions", {}),
        "timings": bundle.get("timings", {}),
        "report_explanation_policy": "bounded_cited_excerpts_and_llm_paraphrase",
    }


def _failure_bundle(
    *,
    operation_id: str,
    query: str,
    strategy: str,
    reason: str,
    guardrail: str,
) -> dict[str, Any]:
    return {
        "contract_version": "1.1",
        "status": "not_ready",
        "operation_id": operation_id,
        "query": query,
        "normalized_query": query.strip(),
        "route": "scientific_evidence",
        "retrieval_strategy": strategy,
        "passages": [],
        "assertions": [],
        "graph_paths": [],
        "citations": [],
        "condition_match": {
            "overall": "not_assessed",
            "details": [reason],
        },
        "warnings": [reason],
        "degraded_components": ["rag"],
        "aspect_coverage": {},
        "index_versions": {},
        "timings": {},
        "guardrail": guardrail,
    }


def _claim_skip_payload(
    *,
    operation_id: str,
    claim: str,
    claim_type: str,
    reason: str,
    recommended_revision: str,
    guardrail: str,
) -> dict[str, Any]:
    """Persist non-blocking verification outcomes for report/audit consumption."""

    return {
        "contract_version": "1.1",
        "operation_id": operation_id,
        "claim": claim,
        "claim_type": claim_type,
        "status": "skipped",
        "observed_checks": [],
        "literature_support": [],
        "contradictory_evidence": [],
        "condition_mismatches": [],
        "citations": [],
        "warnings": [reason],
        "recommended_revision": recommended_revision,
        "guardrail": guardrail,
    }


async def _publish_claim_skip(
    context: ToolContext,
    payload: dict[str, Any],
) -> str:
    return await _write_json_artifact(
        context=context,
        name=f"rag_claim_check_{_safe_step_token(context.step_id)}.json",
        payload=payload,
        description=(
            "RAG claim verification audit result. A skipped/failed verification is "
            "non-blocking but its reason must remain visible to report generation."
        ),
        artifact_type="rag_claim_check",
    )


def _add_focus_metadata(
    payload: dict[str, Any],
    request: RagRetrieveInput,
) -> dict[str, Any]:
    payload["query_tag"] = request.query_tag
    payload["focus_conditions"] = list(request.focus_conditions)
    payload["focus_components"] = list(request.focus_components)
    payload["focus_frequency_bands"] = list(request.focus_frequency_bands)
    return payload


async def _canonical_report_citations(
    context: ToolContext,
    citations: Any,
) -> list[dict[str, Any]]:
    """Deduplicate report citations by source across all RAG retrieval steps.

    Raw evidence keeps every passage-level citation.  Report-facing projections
    use one stable citation per source.  If a later focused query retrieves a
    different passage from an already cited paper, reuse the first report citation
    ID/metadata so downstream report aggregation naturally collapses that paper.
    """

    prior_by_source: dict[str, dict[str, Any]] = {}
    artifacts = await context.repository.list_artifacts(context.run_id)
    for artifact in sorted(
        artifacts,
        key=lambda item: (
            item.created_at.timestamp() if getattr(item, "created_at", None) is not None else 0.0
        ),
    ):
        name = Path(str(getattr(artifact, "relative_path", ""))).name
        if not name.startswith("rag_evidence_") or not name.endswith(".json"):
            continue
        path = context.workspace.resolve_relative(context.run_id, artifact.relative_path)
        try:
            payload = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for citation in dedupe_citations_by_source(payload.get("citations", [])):
            prior_by_source.setdefault(citation_source_key(citation), citation)

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for citation in dedupe_citations_by_source(citations):
        key = citation_source_key(citation)
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(prior_by_source.get(key, citation)))
    return result


async def _publish_report_projection(
    context: ToolContext,
    payload: dict[str, Any],
) -> str:
    return await _write_json_artifact(
        context=context,
        name=f"rag_evidence_{_safe_step_token(context.step_id)}.json",
        payload=payload,
        description=(
            "Report-facing RAG evidence/status projection. Source passage text is intentionally "
            "omitted so report explanations are paraphrased by the LLM."
        ),
    )


async def persist_rag_executor_failure(
    *,
    context: ToolContext,
    tool_name: str,
    raw_input: dict[str, Any],
    observation: Observation,
) -> str | None:
    """Persist an outer ToolExecutor RAG failure without turning it into Run failure.

    Normal backend/timeout errors are converted inside the RAG tools themselves.
    This fallback covers errors that happen *before* or outside ``execute`` (for
    example invalid tool input, an outer executor timeout, or an inactive skill),
    so the final report still has a durable reason to disclose.
    """

    if tool_name not in RAG_TOOL_NAMES or observation.status is ObservationStatus.SUCCESS:
        return None

    expected_prefix = "rag_evidence_" if tool_name == "rag_retrieve" else "rag_claim_check_"
    for artifact in await context.repository.list_artifacts(context.run_id):
        if getattr(artifact, "created_by_step", None) == context.step_id and Path(
            str(getattr(artifact, "relative_path", ""))
        ).name.startswith(expected_prefix):
            return str(artifact.relative_path)

    safe_code = _bounded_reason(observation.error_code or "rag_tool_error", limit=120)
    safe_message = _bounded_reason(observation.message or "RAG tool execution failed")
    reason = f"RAG tool execution failed before a normal result: {safe_code}: {safe_message}"
    operation_id = f"{context.run_id}:{context.step_id}:{tool_name}"

    if tool_name == "rag_retrieve":
        query = _bounded_reason(raw_input.get("query") or "RAG query unavailable", limit=10_000)
        raw_strategy = str(raw_input.get("retrieval_strategy") or "fast")
        strategy = raw_strategy if raw_strategy in {"fast", "graphrag"} else "fast"
        payload = _failure_bundle(
            operation_id=operation_id,
            query=query,
            strategy=strategy,
            reason=reason,
            guardrail="rag_executor_failure_non_blocking",
        )
        payload["query_tag"] = str(raw_input.get("query_tag") or "").strip() or None
        payload["focus_conditions"] = list(raw_input.get("focus_conditions") or [])
        payload["focus_components"] = list(raw_input.get("focus_components") or [])
        payload["focus_frequency_bands"] = list(raw_input.get("focus_frequency_bands") or [])
        return await _publish_report_projection(context, payload)

    claim = _bounded_reason(raw_input.get("claim") or "RAG claim unavailable", limit=10_000)
    raw_claim_type = str(raw_input.get("claim_type") or "INTERPRETATION")
    claim_type = (
        raw_claim_type
        if raw_claim_type in {"OBSERVED", "LITERATURE", "INTERPRETATION"}
        else "INTERPRETATION"
    )
    payload = _claim_skip_payload(
        operation_id=operation_id,
        claim=claim,
        claim_type=claim_type,
        reason=reason,
        recommended_revision=(
            "Keep the claim cautious or omit it because RAG verification did not complete."
        ),
        guardrail="rag_executor_failure_non_blocking",
    )
    return await _publish_claim_skip(context, payload)


def _focus_run_context(run_context: Any, request: RagRetrieveInput) -> Any:
    """Narrow run context to the optional focus selected by the LLM query planner."""

    updates: dict[str, Any] = {}
    if request.focus_conditions:
        focus_conditions = list(dict.fromkeys(request.focus_conditions))
        updates["focus_conditions"] = focus_conditions
    if request.focus_components:
        updates["focus_components"] = list(dict.fromkeys(request.focus_components))
    if request.focus_frequency_bands:
        updates["focus_frequency_bands"] = list(dict.fromkeys(request.focus_frequency_bands))
    if not updates:
        return run_context
    return run_context.model_copy(update=updates)


class RagRetrieveTool:
    input_model: type[BaseModel] = RagRetrieveInput
    output_model: type[BaseModel] = RagRetrieveOutput

    def __init__(
        self,
        client: RagClient,
        *,
        timeout_seconds: float,
        max_calls_per_run: int,
        observation_passages: int,
        default_top_k: int,
        max_top_k: int,
        enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.client = client
        self._enabled = enabled or (lambda: True)
        self.max_calls_per_run = min(max(1, max_calls_per_run), 10)
        self.observation_passages = observation_passages
        self.max_top_k = max(1, max_top_k)
        self.default_top_k = min(default_top_k, self.max_top_k)

        input_schema = RagRetrieveInput.model_json_schema()
        input_schema["properties"]["top_k"]["default"] = self.default_top_k
        input_schema["properties"]["top_k"]["maximum"] = self.max_top_k

        self.spec = ToolSpec(
            name="rag_retrieve",
            description=(
                "Retrieve traceable EEG literature evidence for professional interpretation. "
                "Use retrieval_strategy='fast' by default to skip GraphRAG and minimize latency. "
                "Use retrieval_strategy='graphrag' only for complex relation/multi-hop questions "
                "among ERP/TFR components, conditions, paradigms, mechanisms, regions, or methods. "
                "At the report boundary a dedicated LLM may select the next query from actual "
                "analysis "
                "results; runtime code does not hard-code ERP/TFR topics. RAG failure or budget "
                "exhaustion is returned as "
                "not_ready and "
                "must be reported as a limitation rather than failing report generation."
            ),
            input_schema=input_schema,
            output_schema=RagRetrieveOutput.model_json_schema(),
            permission_level=PermissionLevel.AUTO,
            # The client owns the actual RAG timeout.  Give ToolExecutor a small
            # grace period so the client can convert timeout into a structured
            # not_ready result rather than an outer tool_timeout error.
            timeout_seconds=timeout_seconds + 5.0,
            max_result_size=40_000,
            required_skill=RAG_SKILL_NAME,
        )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        _require_rag_enabled(self._enabled)
        request = RagRetrieveInput.model_validate(tool_input)
        operation_id = f"{context.run_id}:{context.step_id}:rag_retrieve"
        strategy = request.retrieval_strategy
        run = await context.repository.get_run(context.run_id)

        if run.goal.constraints.evidence_mode is EvidenceMode.DISABLED:
            reason = "RAG skipped because this Run has evidence_mode=disabled."
            failure = _failure_bundle(
                operation_id=operation_id,
                query=request.query,
                strategy=strategy,
                reason=reason,
                guardrail="evidence_mode_disabled",
            )
            _add_focus_metadata(failure, request)
            artifact_path = await _publish_report_projection(context, failure)
            compact = compact_evidence_bundle(
                failure,
                artifact_path=artifact_path,
                max_passages=0,
            )
            compact.update(
                retrieval_strategy=strategy,
                query_tag=request.query_tag,
                raw_evidence_artifact_path=None,
                guardrail="evidence_mode_disabled",
            )
            return RagRetrieveOutput.model_validate(compact)

        prior_attempts = await _prior_rag_attempt_count(context)
        if prior_attempts >= self.max_calls_per_run:
            reason = (
                "RAG call budget exhausted: at most "
                f"{self.max_calls_per_run} RAG calls are allowed per Run."
            )
            failure = _failure_bundle(
                operation_id=operation_id,
                query=request.query,
                strategy=strategy,
                reason=reason,
                guardrail="call_budget_exhausted",
            )
            _add_focus_metadata(failure, request)
            artifact_path = await _publish_report_projection(context, failure)
            compact = compact_evidence_bundle(
                failure,
                artifact_path=artifact_path,
                max_passages=0,
            )
            compact.update(
                retrieval_strategy=strategy,
                query_tag=request.query_tag,
                raw_evidence_artifact_path=None,
                guardrail="call_budget_exhausted",
            )
            return RagRetrieveOutput.model_validate(compact)

        selected_top_k = min(
            request.top_k if "top_k" in request.model_fields_set else self.default_top_k,
            self.max_top_k,
        )

        try:
            run_context = _focus_run_context(
                await build_run_analysis_context(context),
                request,
            )
            payload = await self.client.retrieve(
                query=request.query,
                top_k=selected_top_k,
                filters=(
                    request.filters.model_dump(mode="json") if request.filters is not None else None
                ),
                run_context=run_context.model_dump(mode="json"),
                operation_id=operation_id,
                retrieval_strategy=strategy,
            )
            _require_rag_enabled(self._enabled)
            validated = EvidenceBundle.model_validate(payload).model_dump(mode="json")
        except RagFeatureDisabled:
            raise
        except Exception as exc:
            reason = f"RAG retrieval failed: {_bounded_reason(exc)}"
            failure = _failure_bundle(
                operation_id=operation_id,
                query=request.query,
                strategy=strategy,
                reason=reason,
                guardrail="rag_failure_non_blocking",
            )
            _add_focus_metadata(failure, request)
            artifact_path = await _publish_report_projection(context, failure)
            compact = compact_evidence_bundle(
                failure,
                artifact_path=artifact_path,
                max_passages=0,
            )
            compact.update(
                retrieval_strategy=strategy,
                query_tag=request.query_tag,
                raw_evidence_artifact_path=None,
                guardrail="rag_failure_non_blocking",
            )
            return RagRetrieveOutput.model_validate(compact)

        raw_artifact_path = await _write_json_artifact(
            context=context,
            name=f"rag_raw_evidence_{_safe_step_token(context.step_id)}.json",
            payload=validated,
            description=(
                "Full immutable RAG EvidenceBundle with passages, graph paths and citations"
            ),
            artifact_type="rag_raw_evidence",
        )
        report_bundle = {
            **validated,
            "citations": await _canonical_report_citations(
                context,
                validated.get("citations", []),
            ),
        }
        report_payload = _add_focus_metadata(
            _report_projection(report_bundle, strategy=strategy),
            request,
        )
        report_artifact_path = await _publish_report_projection(context, report_payload)

        compact = compact_evidence_bundle(
            report_bundle,
            artifact_path=report_artifact_path,
            max_passages=self.observation_passages,
        )
        compact.update(
            retrieval_strategy=strategy,
            query_tag=request.query_tag,
            raw_evidence_artifact_path=raw_artifact_path,
            guardrail=(
                "Paraphrase RAG evidence in original report prose; never copy excerpts as the "
                "explanation. Use only citation IDs present in this observation/report artifact."
            ),
        )
        return RagRetrieveOutput.model_validate(compact)


class VerifyClaimTool:
    input_model: type[BaseModel] = VerifyClaimInput
    output_model: type[BaseModel] = VerifyClaimOutput

    def __init__(
        self,
        client: RagClient,
        *,
        timeout_seconds: float,
        max_calls_per_run: int,
        enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.client = client
        self._enabled = enabled or (lambda: True)
        self.max_calls_per_run = min(max(1, max_calls_per_run), 10)

        self.spec = ToolSpec(
            name="verify_claim",
            description=(
                "Optionally verify a consequential observed, literature or interpretation claim. "
                "This shares the 10-call per-Run RAG budget. Budget exhaustion or RAG failure is "
                "non-blocking and must be represented as an uncertainty/limitation in the report."
            ),
            input_schema=VerifyClaimInput.model_json_schema(),
            output_schema=VerifyClaimOutput.model_json_schema(),
            permission_level=PermissionLevel.AUTO,
            timeout_seconds=timeout_seconds + 5.0,
            max_result_size=30_000,
            required_skill=RAG_SKILL_NAME,
        )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        _require_rag_enabled(self._enabled)
        request = VerifyClaimInput.model_validate(tool_input)
        operation_id = f"{context.run_id}:{context.step_id}:verify_claim"
        run = await context.repository.get_run(context.run_id)

        prior_attempts = await _prior_rag_attempt_count(context)
        if prior_attempts >= self.max_calls_per_run:
            reason = (
                "RAG verification skipped: call budget exhausted at "
                f"{self.max_calls_per_run} calls for this Run."
            )
            revision = (
                "Keep the claim cautious or omit it; verification was not completed because "
                "the RAG call budget was exhausted."
            )
            failure = _claim_skip_payload(
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                reason=reason,
                recommended_revision=revision,
                guardrail="call_budget_exhausted",
            )
            artifact_path = await _publish_claim_skip(context, failure)
            return VerifyClaimOutput(
                contract_version="1.1",
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                claim_status="SKIPPED",
                observed_checks=[],
                literature_support_count=0,
                contradictory_evidence_count=0,
                condition_mismatches=[],
                citations=[],
                warnings=[reason],
                recommended_revision=revision,
                verification_artifact_path=artifact_path,
                guardrail="call_budget_exhausted",
            )

        if run.goal.constraints.evidence_mode is EvidenceMode.DISABLED:
            reason = "RAG verification skipped because evidence_mode=disabled."
            revision = "Do not make a literature-dependent claim without evidence."
            skipped = _claim_skip_payload(
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                reason=reason,
                recommended_revision=revision,
                guardrail="evidence_mode_disabled",
            )
            artifact_path = await _publish_claim_skip(context, skipped)
            return VerifyClaimOutput(
                contract_version="1.1",
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                claim_status="SKIPPED",
                observed_checks=[],
                literature_support_count=0,
                contradictory_evidence_count=0,
                condition_mismatches=[],
                citations=[],
                warnings=[reason],
                recommended_revision=revision,
                verification_artifact_path=artifact_path,
                guardrail="evidence_mode_disabled",
            )

        try:
            run_context = await build_run_analysis_context(context)
            payload = await self.client.verify_claim(
                claim=request.claim,
                claim_type=request.claim_type,
                filters=(
                    request.filters.model_dump(mode="json") if request.filters is not None else None
                ),
                run_context=run_context.model_dump(mode="json"),
                operation_id=operation_id,
            )
            _require_rag_enabled(self._enabled)
            validated = ClaimCheckResult.model_validate(payload).model_dump(mode="json")
        except RagFeatureDisabled:
            raise
        except Exception as exc:
            reason = f"RAG claim verification failed: {_bounded_reason(exc)}"
            revision = "Keep the claim cautious or omit it because literature verification failed."
            failure = _claim_skip_payload(
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                reason=reason,
                recommended_revision=revision,
                guardrail="rag_failure_non_blocking",
            )
            artifact_path = await _publish_claim_skip(context, failure)
            return VerifyClaimOutput(
                contract_version="1.1",
                operation_id=operation_id,
                claim=request.claim,
                claim_type=request.claim_type,
                claim_status="SKIPPED",
                observed_checks=[],
                literature_support_count=0,
                contradictory_evidence_count=0,
                condition_mismatches=[],
                citations=[],
                warnings=[reason],
                recommended_revision=revision,
                verification_artifact_path=artifact_path,
                guardrail="rag_failure_non_blocking",
            )

        artifact_name = f"rag_claim_check_{_safe_step_token(context.step_id)}.json"
        artifact_path = await _write_json_artifact(
            context=context,
            name=artifact_name,
            payload=validated,
            description="Full immutable RAG claim verification result",
            artifact_type="rag_claim_check",
        )

        compact = compact_claim_check(validated, artifact_path=artifact_path)
        return VerifyClaimOutput.model_validate(compact)


def build_rag_tools(
    client: RagClient,
    settings: Any,
    *,
    enabled: Callable[[], bool] | None = None,
) -> list[Any]:
    """Build the two read-only Harness tools with deployment-specific limits."""

    return [
        RagRetrieveTool(
            client,
            timeout_seconds=settings.rag_timeout_seconds,
            max_calls_per_run=settings.rag_max_calls_per_run,
            observation_passages=settings.rag_observation_passages,
            default_top_k=settings.rag_default_top_k,
            max_top_k=settings.rag_max_top_k,
            enabled=enabled,
        ),
        VerifyClaimTool(
            client,
            timeout_seconds=settings.rag_timeout_seconds,
            max_calls_per_run=settings.rag_max_calls_per_run,
            enabled=enabled,
        ),
    ]
