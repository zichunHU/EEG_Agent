"""Stable, lazy public API for the EEG literature RAG subsystem.

The Harness imports ``rag.integration`` even when RAG is disabled.  Keep the
package root free of service/index side effects so importing policy and schema
modules never initializes LlamaIndex, Qdrant, embedding clients, or the corpus.
``RagService`` remains available through a lazy attribute for standalone users.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rag.models import (
    BuildResult,
    CitationAnswer,
    ClaimCheckResult,
    DiagnosticResult,
    EvidenceBundle,
    ImportResult,
    RagError,
    RagStatus,
    RunAnalysisContext,
)

if TYPE_CHECKING:
    from rag.service import RagService

__all__ = [
    "BuildResult",
    "CitationAnswer",
    "ClaimCheckResult",
    "DiagnosticResult",
    "EvidenceBundle",
    "ImportResult",
    "RagError",
    "RagService",
    "RagStatus",
    "RunAnalysisContext",
]


def __getattr__(name: str) -> Any:
    if name == "RagService":
        from rag.service import RagService

        return RagService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
