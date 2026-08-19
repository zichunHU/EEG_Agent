"""Deterministic completion checks for conditionally required RAG evidence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, Field

from .phase import (
    literature_requirements,
    post_analysis_rag_steps,
    valid_nonblocking_rag_failure,
)

_MAX_ACCEPTANCE_JSON_BYTES = 4 * 1024 * 1024


class EvidenceArtifactProjection(BaseModel):
    """Versioned report-facing RAG Artifact contract with legacy field compatibility."""

    contract_version: str = "1.1"
    rag_status: str = Field(validation_alias=AliasChoices("rag_status", "status"))
    citations: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    condition_match: dict[str, Any] = Field(default_factory=dict)


async def _read_json(path: Path) -> dict[str, Any] | None:
    def read_payload() -> object:
        if not path.is_file() or path.is_symlink():
            return None
        if path.stat().st_size > _MAX_ACCEPTANCE_JSON_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        payload = await asyncio.to_thread(read_payload)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _post_analysis_rag_step_ids(steps: list[Any] | None) -> set[str] | None:
    """Return RAG retrieve step IDs that occurred after the latest analysis.

    ``None`` means no step history was supplied and callers should fall back to
    artifact-only compatibility behavior. An empty set means step history was
    supplied but no valid post-analysis retrieval attempt exists.
    """

    if steps is None:
        return None
    return {str(step.step_id) for step in post_analysis_rag_steps(steps, tool_name="rag_retrieve")}


def _latest_successful_bundle_bindings_path(
    steps: list[Any] | None,
    artifact_paths: set[str],
) -> str | None:
    """Resolve bindings from the newest successful immutable bundle publication."""

    if steps is None:
        return None
    for step in reversed(steps):
        if getattr(getattr(step, "plan", None), "tool_name", None) != "assemble_analysis_bundle":
            continue
        observation = getattr(step, "observation", None)
        if str(getattr(observation, "status", "")) != "success":
            continue
        content = getattr(observation, "content", None)
        result = content.get("result") if isinstance(content, dict) else None
        path = result.get("bindings") if isinstance(result, dict) else None
        if isinstance(path, str) and path in artifact_paths:
            return path
    return None


async def conditional_rag_completion_gaps(
    *,
    run: Any,
    artifacts: list[Any],
    workspace: Any,
    rag_available: bool,
    steps: list[Any] | None = None,
) -> list[str]:
    """Validate mandatory RAG attempt and literature binding semantics.

    When RAG is registered and the Run has an interpretive goal or completed
    behavioral/ERP/TFR analysis, one retrieval attempt must occur after the latest
    successful analysis before completion. The attempt may fail, time out, report
    ``not_ready`` or hit the call budget: those are valid non-blocking states as
    long as the report-facing RAG artifact preserves an explicit failure reason.

    When retrieval returns usable literature evidence, citation and report-binding
    integrity remain strict. This function intentionally never requires a retry of
    a failed RAG operation.
    """

    if not rag_available:
        return []
    requirements = literature_requirements(run=run, steps=steps or [])
    analytical_artifacts_exist = any(
        (
            item.relative_path.startswith("artifacts/behavior_")
            or item.relative_path.startswith("artifacts/erp_")
            or item.relative_path.startswith("artifacts/tfr_")
        )
        and item.relative_path.endswith("_result.json")
        for item in artifacts
    )
    post_analysis_required = (
        requirements.post_analysis_literature_required or analytical_artifacts_exist
    )
    if not (requirements.literature_required or post_analysis_required):
        return []

    allowed_step_ids = (
        _post_analysis_rag_step_ids(steps)
        if post_analysis_required
        else (
            {
                str(step.step_id)
                for step in steps or []
                if getattr(getattr(step, "plan", None), "tool_name", None) == "rag_retrieve"
            }
            if steps is not None
            else None
        )
    )
    rag_artifacts = [
        item
        for item in artifacts
        if Path(item.relative_path).name.startswith("rag_evidence_")
        and item.relative_path.endswith(".json")
        and (allowed_step_ids is None or getattr(item, "created_by_step", None) in allowed_step_ids)
    ]
    if not rag_artifacts:
        # An outer ToolExecutor failure is still a valid RAG attempt. It must not
        # block report completion; the final report reads the persisted step
        # observation and discloses its error_code/message. A successful RAG step
        # without its evidence artifact is still an integrity failure.
        if allowed_step_ids is not None and steps is not None:
            for step in steps:
                if str(getattr(step, "step_id", "")) not in allowed_step_ids:
                    continue
                if valid_nonblocking_rag_failure(step):
                    return []
        requirement = (
            "A post-analysis RAG retrieval attempt is required before report completion"
            if post_analysis_required
            else "A literature RAG retrieval attempt is required before report completion"
        )
        return [requirement]

    citation_ids: set[str] = set()
    rag_paths = {item.relative_path for item in rag_artifacts}
    usable_bundle = False
    attempted_bundle = False
    nonusable_reason_recorded = False
    for artifact in rag_artifacts:
        payload = await _read_json(workspace.resolve_relative(run.run_id, artifact.relative_path))
        if payload is None:
            continue
        attempted_bundle = True
        try:
            projection = EvidenceArtifactProjection.model_validate(payload)
        except ValueError:
            continue
        status = projection.rag_status
        if status in {"ready", "partial"}:
            usable_bundle = True
        else:
            warnings = projection.warnings
            condition_match = projection.condition_match
            details = (
                condition_match.get("details", []) if isinstance(condition_match, dict) else []
            )
            nonusable_reason_recorded = (
                bool(
                    (isinstance(warnings, list) and any(str(item).strip() for item in warnings))
                    or (isinstance(details, list) and any(str(item).strip() for item in details))
                )
                or nonusable_reason_recorded
            )
        citations = projection.citations
        if isinstance(citations, list):
            for citation in citations:
                if isinstance(citation, dict) and isinstance(citation.get("citation_id"), str):
                    citation_ids.add(citation["citation_id"])

    if not attempted_bundle:
        return ["The post-analysis RAG attempt artifact is unreadable"]

    # Non-blocking failure semantics: the report proceeds, but the failure reason
    # must be durable so the deterministic audit section can always disclose it.
    if not usable_bundle:
        return (
            []
            if nonusable_reason_recorded
            else ["The failed/not-ready RAG attempt is missing an auditable failure reason"]
        )

    if not citation_ids:
        return ["Usable RAG evidence contains no traceable citations"]

    artifact_paths = {item.relative_path for item in artifacts}
    bindings_path = _latest_successful_bundle_bindings_path(steps, artifact_paths)
    if bindings_path is None and "artifacts/report_bindings.json" in artifact_paths:
        # Compatibility for callers and legacy Runs without complete Step history.
        bindings_path = "artifacts/report_bindings.json"
    bindings_artifact = next(
        (item for item in artifacts if item.relative_path == bindings_path),
        None,
    )
    if bindings_artifact is None:
        return ["report_bindings.json is required for literature-backed claims"]
    bindings = await _read_json(
        workspace.resolve_relative(run.run_id, bindings_artifact.relative_path)
    )
    claims = bindings.get("claims", []) if bindings else []
    if not isinstance(claims, list):
        return ["report_bindings.json has an invalid claims structure"]

    has_bound_literature_claim = False
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        literature = claim.get("literature_evidence", [])
        bound_ids = claim.get("citation_ids", [])
        if not isinstance(literature, list) or not isinstance(bound_ids, list):
            return ["Literature evidence and citation_ids must be lists"]
        literature_paths = {
            item.get("path")
            for item in literature
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        }
        normalized_ids = {item for item in bound_ids if isinstance(item, str)}
        if literature_paths or normalized_ids:
            if not literature_paths <= rag_paths:
                return ["A report claim references a non-RAG literature artifact"]
            if not normalized_ids:
                return ["A literature-backed report claim is missing citation_ids"]
            if not normalized_ids <= citation_ids:
                return ["A report claim contains citation IDs absent from RAG evidence"]
            has_bound_literature_claim = True

    if not has_bound_literature_claim:
        return [
            "At least one interpretation claim must bind usable RAG literature "
            "evidence and citations"
        ]
    return []
