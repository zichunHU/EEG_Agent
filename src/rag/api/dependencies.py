"""Dependency injection and lifecycle management for the sidecar."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol

from fastapi import Request

from rag.api.config import RagApiSettings
from rag.config import RagSettings
from rag.models import (
    ClaimCheckResult,
    ClaimType,
    DiagnosticResult,
    EvidenceBundle,
    RagStatus,
    RetrievalFilters,
    RunAnalysisContext,
)
from rag.service import RagService


class RagServiceProtocol(Protocol):
    async def retrieve(
        self,
        query: str,
        top_k: int = 8,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        run_context: RunAnalysisContext | dict[str, Any] | None = None,
        operation_id: str | None = None,
        retrieval_strategy: str = "fast",
        *,
        resume: bool = False,
    ) -> EvidenceBundle: ...

    async def verify_claim(
        self,
        claim: str,
        claim_type: ClaimType | str,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        run_context: RunAnalysisContext | dict[str, Any] | None = None,
        operation_id: str | None = None,
    ) -> ClaimCheckResult: ...

    async def status(self) -> RagStatus: ...

    async def doctor(self) -> DiagnosticResult: ...

    async def close(self) -> None: ...


@dataclass(slots=True)
class RagApiRuntime:
    service: RagServiceProtocol
    retrieval_semaphore: asyncio.Semaphore
    verification_semaphore: asyncio.Semaphore
    _closed: bool = field(default=False, init=False)

    async def close(self) -> None:
        """Close the singleton service exactly once."""

        if self._closed:
            return
        self._closed = True
        await self.service.close()


async def create_runtime(
    *,
    api_settings: RagApiSettings,
    rag_settings: RagSettings | None = None,
    rag_service: RagServiceProtocol | None = None,
) -> RagApiRuntime:
    """Create one process-wide service and bounded request semaphores."""

    service: RagServiceProtocol
    if rag_service is None:
        concrete_service = RagService(rag_settings)
        await concrete_service.repository.initialize()
        await concrete_service.warmup()
        service = concrete_service
    else:
        service = rag_service

    return RagApiRuntime(
        service=service,
        retrieval_semaphore=asyncio.Semaphore(api_settings.max_concurrent_retrievals),
        verification_semaphore=asyncio.Semaphore(api_settings.max_concurrent_verifications),
    )


def get_runtime(request: Request) -> RagApiRuntime:
    """Read the runtime installed by the application lifespan."""

    runtime = getattr(request.app.state, "rag_runtime", None)
    if not isinstance(runtime, RagApiRuntime):
        raise RuntimeError("RAG runtime is not initialized")
    return runtime
