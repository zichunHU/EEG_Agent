"""Compact Harness observations that preserve citations and quality signals."""

from __future__ import annotations

from typing import Any


def _clip(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _score(passage: dict[str, Any]) -> float | None:
    for key in ("rerank_score", "fusion_score", "dense_score", "fts_score"):
        value = passage.get(key)
        if isinstance(value, int | float):
            return round(float(value), 6)
    return None


def citation_source_key(item: dict[str, Any]) -> str:
    """Return a stable report-level key for one literature source.

    RAG ranks passages, so the same paper can legitimately contribute multiple
    passages. Report citations, however, should not spend multiple slots on the
    same source. Prefer source_id, then DOI/URL/title as fallbacks.
    """

    for key in ("source_id", "doi", "canonical_url", "title"):
        value = str(item.get(key) or "").strip()
        if value:
            return f"{key}:{value.casefold()}"
    return f"passage:{str(item.get('passage_id') or item.get('citation_id') or '').casefold()}"


def dedupe_citations_by_source(citations: Any) -> list[dict[str, Any]]:
    """Keep one citation per source while preserving retrieval order."""

    if not isinstance(citations, list):
        return []
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in citations:
        if not isinstance(item, dict):
            continue
        key = citation_source_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def compact_evidence_bundle(
    bundle: dict[str, Any],
    *,
    artifact_path: str,
    max_passages: int,
) -> dict[str, Any]:
    passages = bundle.get("passages", [])
    compact_passages: list[dict[str, Any]] = []
    if isinstance(passages, list):
        for passage in passages[:max_passages]:
            if not isinstance(passage, dict):
                continue
            compact_passages.append(
                {
                    "passage_id": passage.get("passage_id"),
                    "source_id": passage.get("source_id"),
                    "excerpt": _clip(passage.get("text"), 900),
                    "section_title": passage.get("section_title"),
                    "locator": passage.get("source_location"),
                    "score": _score(passage),
                    "evidence_role": passage.get("evidence_role"),
                    "aspect_hits": passage.get("aspect_hits", []),
                }
            )
    citations = dedupe_citations_by_source(bundle.get("citations", []))
    compact_citations = [
        {
            "citation_id": item.get("citation_id"),
            "source_id": item.get("source_id"),
            "passage_id": item.get("passage_id"),
            "title": _clip(item.get("title"), 400),
            "locator": _clip(item.get("locator"), 400),
            "doi": item.get("doi"),
            "canonical_url": item.get("canonical_url"),
            "complete": item.get("complete", False),
            "warnings": item.get("warnings", []),
        }
        for item in citations
    ]
    graph_paths = bundle.get("graph_paths", [])
    compact_graph = (
        [
            {
                "entity_id": item.get("entity_id"),
                "assertion_id": item.get("assertion_id"),
                "passage_id": item.get("passage_id"),
                "predicate": item.get("predicate"),
                "path_score": item.get("path_score"),
                "explanation": _clip(item.get("explanation"), 500),
            }
            for item in graph_paths[:8]
            if isinstance(item, dict)
        ]
        if isinstance(graph_paths, list)
        else []
    )
    return {
        "contract_version": bundle.get("contract_version"),
        "rag_status": bundle.get("status"),
        "operation_id": bundle.get("operation_id"),
        "query": bundle.get("query"),
        "normalized_query": bundle.get("normalized_query"),
        "route": bundle.get("route"),
        "evidence_count": len(passages) if isinstance(passages, list) else 0,
        "citation_count": len(compact_citations),
        "evidence": compact_passages,
        "graph_relations": compact_graph,
        "citations": compact_citations,
        "condition_match": bundle.get("condition_match", {}),
        "warnings": bundle.get("warnings", []),
        "degraded_components": bundle.get("degraded_components", []),
        "aspect_coverage": bundle.get("aspect_coverage", {}),
        "index_versions": bundle.get("index_versions", {}),
        "timings": bundle.get("timings", {}),
        "evidence_artifact_path": artifact_path,
        "guardrail": (
            "Use only citation IDs present in this observation/artifact. Treat partial or "
            "not_ready status, condition mismatch and warnings as uncertainty signals."
        ),
    }


def compact_claim_check(result: dict[str, Any], *, artifact_path: str) -> dict[str, Any]:
    citations = dedupe_citations_by_source(result.get("citations", []))
    compact_citations = [
        {
            "citation_id": item.get("citation_id"),
            "source_id": item.get("source_id"),
            "passage_id": item.get("passage_id"),
            "title": _clip(item.get("title"), 400),
            "locator": _clip(item.get("locator"), 400),
            "doi": item.get("doi"),
            "complete": item.get("complete", False),
            "warnings": item.get("warnings", []),
        }
        for item in citations
        if isinstance(item, dict)
    ]
    return {
        "contract_version": result.get("contract_version"),
        "operation_id": result.get("operation_id"),
        "claim": result.get("claim"),
        "claim_type": result.get("claim_type"),
        "claim_status": result.get("status"),
        "observed_checks": result.get("observed_checks", []),
        "literature_support_count": len(result.get("literature_support", [])),
        "contradictory_evidence_count": len(result.get("contradictory_evidence", [])),
        "condition_mismatches": result.get("condition_mismatches", []),
        "citations": compact_citations,
        "warnings": result.get("warnings", []),
        "recommended_revision": result.get("recommended_revision"),
        "verification_artifact_path": artifact_path,
        "guardrail": (
            "A contradicted, unsupported or insufficient-context claim must be revised or "
            "reported cautiously; citation IDs may not be invented."
        ),
    }
