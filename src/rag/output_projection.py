"""Compact, stable output projections for CLI and evaluation reports."""

from __future__ import annotations

from typing import Any

_DEFAULT_EVIDENCE_LIMIT = 5
_DEFAULT_SUMMARY_CHARS = 180
_LOW_SIGNAL_WARNINGS = {"PAGE_LOCATION_UNAVAILABLE"}


def summarize_text(text: Any, *, max_chars: int = _DEFAULT_SUMMARY_CHARS) -> str:
    """Collapse whitespace and return a short evidence synopsis."""

    normalized = " ".join(str(text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max(1, max_chars - 1)].rstrip() + "…"


def _score(passage: dict[str, Any]) -> tuple[float | None, str]:
    rerank = passage.get("rerank_score")
    if rerank is not None:
        return round(float(rerank), 4), "rerank"
    fusion = passage.get("fusion_score")
    if fusion is not None:
        return round(float(fusion), 4), "fusion"
    return None, "none"


def compact_evidence(
    passages: list[dict[str, Any]],
    citations: list[dict[str, Any]] | None = None,
    *,
    limit: int = _DEFAULT_EVIDENCE_LIMIT,
    summary_chars: int = _DEFAULT_SUMMARY_CHARS,
) -> list[dict[str, Any]]:
    """Project verbose passage objects into concise source/score/summary items."""

    citation_by_passage = {
        str(item.get("passage_id")): item for item in (citations or []) if item.get("passage_id")
    }
    output: list[dict[str, Any]] = []
    for passage in passages[:limit]:
        passage_id = str(passage.get("passage_id") or "")
        citation = citation_by_passage.get(passage_id, {})
        score, score_type = _score(passage)
        locator = citation.get("locator") or passage.get("source_location")
        output.append(
            {
                "source": citation.get("title") or passage.get("source_id"),
                "source_id": passage.get("source_id"),
                "passage_id": passage_id,
                "locator": locator,
                "relevance_score": score,
                "score_type": score_type,
                "summary": summarize_text(passage.get("text"), max_chars=summary_chars),
            }
        )
    return output



def compact_warnings(warnings: list[Any]) -> list[str]:
    """Keep actionable warnings in concise output; full logs retain all warnings."""

    return [
        str(item)
        for item in dict.fromkeys(warnings)
        if str(item) not in _LOW_SIGNAL_WARNINGS
    ]

def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    preferred = (
        "citation_completeness",
        "route_accuracy",
        "entity_coverage",
        "required_fields_accuracy",
        "source_language_accuracy",
        "status_accuracy",
        "warning_accuracy",
        "must_avoid_accuracy",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "assertion_grounding_rate",
        "unsupported_claim_rate",
        "claim_status_accuracy",
        "mean_latency_ms",
        "p95_latency_ms",
    )
    output: dict[str, Any] = {}
    for key in preferred:
        value = metrics.get(key)
        if value is None:
            continue
        output[key] = round(float(value), 4)
    return output


def _compact_case(case: dict[str, Any], *, evidence_limit: int) -> dict[str, Any]:
    checks = {
        key: round(float(value), 4)
        for key in (
            "recall_at_k",
            "reciprocal_rank",
            "ndcg_at_k",
            "citation_completeness",
            "route_accuracy",
            "entity_coverage",
            "required_fields_accuracy",
            "source_language_accuracy",
            "status_accuracy",
            "warning_accuracy",
            "must_avoid_accuracy",
            "condition_match_accuracy",
        )
        if (value := case.get(key)) is not None
    }
    evidence = []
    for item in list(case.get("evidence") or [])[:evidence_limit]:
        evidence.append(
            {
                "source": item.get("source_title") or item.get("source_id"),
                "source_id": item.get("source_id"),
                "passage_id": item.get("passage_id"),
                "locator": item.get("locator"),
                "relevance_score": item.get("relevance_score"),
                "score_type": item.get("score_type"),
                "summary": item.get("summary"),
            }
        )
    return {
        "case_id": case.get("case_id"),
        "query": case.get("query"),
        "status": case.get("status"),
        "route": case.get("route"),
        "latency_ms": round(float(case.get("latency_ms") or 0.0), 2),
        "checks": checks,
        "evidence": evidence,
        "warnings": compact_warnings(list(case.get("warnings") or [])),
    }


def project_payload(
    payload: dict[str, Any],
    *,
    evidence_limit: int = _DEFAULT_EVIDENCE_LIMIT,
    summary_chars: int = _DEFAULT_SUMMARY_CHARS,
) -> dict[str, Any]:
    """Return a concise JSON-safe representation of a public model payload."""

    if "answer" in payload and isinstance(payload.get("evidence"), dict):
        evidence_bundle = payload["evidence"]
        return {
            "status": payload.get("status"),
            "query": payload.get("query"),
            "answer": payload.get("answer"),
            "citation_coverage": payload.get("citation_coverage"),
            "evidence": compact_evidence(
                list(evidence_bundle.get("passages") or []),
                list(payload.get("citations") or evidence_bundle.get("citations") or []),
                limit=evidence_limit,
                summary_chars=summary_chars,
            ),
            "warnings": compact_warnings(list(payload.get("warnings") or [])),
        }

    if "passages" in payload:
        return {
            "status": payload.get("status"),
            "query": payload.get("query"),
            "route": payload.get("route"),
            "evidence_count": len(payload.get("passages") or []),
            "evidence": compact_evidence(
                list(payload.get("passages") or []),
                list(payload.get("citations") or []),
                limit=evidence_limit,
                summary_chars=summary_chars,
            ),
            "warnings": compact_warnings(list(payload.get("warnings") or [])),
        }

    if "cases" in payload and "metrics" in payload:
        return {
            "status": payload.get("status"),
            "summary": _compact_metrics(dict(payload.get("metrics") or {})),
            "cases": [
                _compact_case(case, evidence_limit=evidence_limit)
                for case in list(payload.get("cases") or [])
            ],
            "output_path": payload.get("output_path"),
        }

    return payload
