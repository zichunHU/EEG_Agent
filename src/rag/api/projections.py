"""Safe projections from internal RAG models to public HTTP models."""

from __future__ import annotations

import re
from pathlib import Path

from rag.api.schemas import PublicRagStatus, RagCounts, RagIndexVersions
from rag.models import SCHEMA_VERSION, DiagnosticCheck, DiagnosticResult, RagStatus

_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_EMBEDDED_ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9])(?:/[A-Za-z0-9._~-]+){2,}")


def project_status(status: RagStatus) -> PublicRagStatus:
    """Remove storage paths while retaining public readiness metadata."""

    return PublicRagStatus(
        ready=status.ready,
        counts=RagCounts(
            sources=status.source_count,
            passages=status.passage_count,
            assertions=status.assertion_count,
            entities=status.entity_count,
        ),
        index_versions=RagIndexVersions(
            corpus=status.corpus_version,
            graph=status.graph_version,
            embedding=status.embedding_version,
            reranker=status.reranker_version,
            schema_version=SCHEMA_VERSION,
        ),
        qdrant_collection=status.qdrant_collection,
        warnings=status.warnings,
    )


def _contains_absolute_path(detail: str) -> bool:
    candidate = detail.strip()
    return (
        Path(candidate).is_absolute()
        or bool(_WINDOWS_ABSOLUTE_PATH.match(candidate))
        or bool(_EMBEDDED_ABSOLUTE_PATH.search(candidate))
    )


def project_diagnostic(result: DiagnosticResult) -> DiagnosticResult:
    """Return diagnostics without exposing local absolute paths."""

    checks: list[DiagnosticCheck] = []
    for check in result.checks:
        detail = check.detail
        if _contains_absolute_path(detail):
            detail = (
                "SQLite/FTS database configured"
                if check.name == "sqlite_fts5"
                else f"{check.name} configured"
            )
        checks.append(check.model_copy(update={"detail": detail}))
    return result.model_copy(update={"checks": checks})
