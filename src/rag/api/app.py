"""FastAPI application factory for the read-only RAG sidecar."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag.api.auth import require_rag_token, validate_auth_configuration
from rag.api.config import RagApiSettings, get_api_settings
from rag.api.dependencies import (
    RagApiRuntime,
    RagServiceProtocol,
    create_runtime,
    get_runtime,
)
from rag.api.errors import error_response, register_exception_handlers
from rag.api.logging_config import configure_logging
from rag.api.projections import project_diagnostic, project_status
from rag.api.schemas import (
    LiveResponse,
    PublicRagStatus,
    RagApiErrorResponse,
    ReadyResponse,
    RetrieveRequest,
    VerifyClaimRequest,
)
from rag.config import RagSettings
from rag.models import ClaimCheckResult, DiagnosticResult, EvidenceBundle

logger = logging.getLogger("rag.api.app")

RuntimeDependency = Annotated[RagApiRuntime, Depends(get_runtime)]
AuthDependency = Annotated[None, Depends(require_rag_token)]


def _exception_code(exc: Exception) -> str:
    """Return the same coarse error code the public exception layer will use."""

    explicit = getattr(exc, "code", None)
    if explicit:
        return str(explicit)
    if isinstance(exc, OSError):
        return "RAG_IO_UNAVAILABLE"
    if isinstance(exc, TimeoutError):
        return "RAG_TIMEOUT"
    return "RAG_INTERNAL_ERROR"


class RequestBodyLimitMiddleware:
    """Reject oversized request bodies without buffering normal requests."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    if int(value) > self.max_bytes:
                        response = error_response(
                            http_status=status.HTTP_413_CONTENT_TOO_LARGE,
                            code="RAG_REQUEST_TOO_LARGE",
                            message="RAG request body is too large",
                        )
                        await response(scope, receive, send)
                        return
                except ValueError:
                    break

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _RequestBodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyTooLarge:
            response = error_response(
                http_status=status.HTTP_413_CONTENT_TOO_LARGE,
                code="RAG_REQUEST_TOO_LARGE",
                message="RAG request body is too large",
            )
            await response(scope, receive, send)


class _RequestBodyTooLarge(HTTPException):
    def __init__(self) -> None:
        super().__init__(status_code=status.HTTP_413_CONTENT_TOO_LARGE)


def _error_responses() -> dict[int | str, dict[str, Any]]:
    return {
        401: {"model": RagApiErrorResponse, "description": "Missing authentication token"},
        403: {"model": RagApiErrorResponse, "description": "Invalid authentication token"},
        413: {"model": RagApiErrorResponse, "description": "Request body is too large"},
        422: {"model": RagApiErrorResponse, "description": "Invalid request contract"},
        500: {"model": RagApiErrorResponse, "description": "Internal RAG failure"},
        503: {"model": RagApiErrorResponse, "description": "RAG dependency unavailable"},
    }


def create_app(
    *,
    api_settings: RagApiSettings | None = None,
    rag_settings: RagSettings | None = None,
    rag_service: RagServiceProtocol | None = None,
) -> FastAPI:
    """Create an app without constructing the heavyweight service at import time."""

    settings = api_settings or get_api_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        validate_auth_configuration(settings)
        runtime = await create_runtime(
            api_settings=settings,
            rag_settings=rag_settings,
            rag_service=rag_service,
        )
        application.state.rag_runtime = runtime
        try:
            if settings.startup_check_status:
                current_status = await runtime.service.status()
                if settings.startup_fail_if_index_not_ready and not current_status.ready:
                    raise RuntimeError("RAG index is not ready")
            yield
        finally:
            await runtime.close()

    application = FastAPI(
        title="EEG Agent RAG Evidence Service",
        description="Read-only EEG literature retrieval and claim-verification service.",
        version="0.1.0",
        lifespan=lifespan,
        openapi_url="/openapi.json" if settings.expose_openapi else None,
        docs_url="/docs" if settings.expose_openapi else None,
        redoc_url="/redoc" if settings.expose_openapi else None,
    )

    def api_settings_dependency() -> RagApiSettings:
        return settings

    application.dependency_overrides[get_api_settings] = api_settings_dependency
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=settings.request_body_limit_bytes,
    )
    register_exception_handlers(application)

    @application.get(
        "/health/live",
        response_model=LiveResponse,
        status_code=status.HTTP_200_OK,
        summary="Liveness probe",
        description="Reports only that the HTTP process is alive.",
        tags=["health"],
    )
    async def live() -> LiveResponse:
        return LiveResponse()

    @application.get(
        "/health/ready",
        response_model=ReadyResponse,
        status_code=status.HTTP_200_OK,
        responses={503: {"model": ReadyResponse, "description": "RAG index is not ready"}},
        summary="Readiness probe",
        description="Checks the current RAG index and dependency readiness.",
        tags=["health"],
    )
    async def ready(runtime: RuntimeDependency) -> Response:
        current_status = await runtime.service.status()
        payload = ReadyResponse(
            status="ready" if current_status.ready else "not_ready",
            warnings=current_status.warnings,
        )
        return JSONResponse(
            status_code=(
                status.HTTP_200_OK if current_status.ready else status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            content=payload.model_dump(mode="json"),
        )

    @application.get(
        "/v1/status",
        response_model=PublicRagStatus,
        status_code=status.HTTP_200_OK,
        responses=_error_responses(),
        summary="RAG status",
        description="Returns public index versions and counts without local storage paths.",
        tags=["rag"],
    )
    async def rag_status(
        runtime: RuntimeDependency,
        _: AuthDependency,
    ) -> PublicRagStatus:
        return project_status(await runtime.service.status())

    if settings.expose_doctor_endpoint:

        @application.get(
            "/v1/doctor",
            response_model=DiagnosticResult,
            status_code=status.HTTP_200_OK,
            responses=_error_responses(),
            summary="RAG diagnostics",
            description="Returns sanitized dependency diagnostics.",
            tags=["rag"],
        )
        async def doctor(
            runtime: RuntimeDependency,
            _: AuthDependency,
        ) -> DiagnosticResult:
            return project_diagnostic(await runtime.service.doctor())

    @application.post(
        "/v1/retrieve",
        response_model=EvidenceBundle,
        status_code=status.HTTP_200_OK,
        responses=_error_responses(),
        summary="Retrieve EEG evidence",
        description="Calls RagService.retrieve and returns the existing EvidenceBundle contract.",
        tags=["rag"],
    )
    async def retrieve(
        payload: RetrieveRequest,
        request: Request,
        runtime: RuntimeDependency,
        _: AuthDependency,
    ) -> EvidenceBundle:
        request.state.operation_id = payload.operation_id
        started = time.perf_counter()
        try:
            async with runtime.retrieval_semaphore:
                bundle = await runtime.service.retrieve(
                    query=payload.query,
                    top_k=payload.top_k,
                    filters=payload.filters,
                    run_context=payload.run_context,
                    operation_id=payload.operation_id,
                    retrieval_strategy=payload.retrieval_strategy,
                    resume=payload.resume,
                )
        except Exception as exc:
            logger.error(
                "rag retrieve failed operation_id=%s route_path=/v1/retrieve "
                "query_length=%d top_k=%d has_run_context=%s error_type=%s "
                "error_code=%s duration_ms=%d",
                payload.operation_id,
                len(payload.query),
                payload.top_k,
                payload.run_context is not None,
                type(exc).__name__,
                _exception_code(exc),
                round((time.perf_counter() - started) * 1000),
            )
            raise
        logger.info(
            "rag retrieve completed operation_id=%s route_path=/v1/retrieve "
            "query_length=%d top_k=%d has_run_context=%s status=%s passages=%d "
            "citations=%d warnings=%d degraded_components=%d duration_ms=%d http_status=200",
            bundle.operation_id,
            len(payload.query),
            payload.top_k,
            payload.run_context is not None,
            bundle.status,
            len(bundle.passages),
            len(bundle.citations),
            len(bundle.warnings),
            len(bundle.degraded_components),
            round((time.perf_counter() - started) * 1000),
        )
        return bundle

    @application.post(
        "/v1/verify-claim",
        response_model=ClaimCheckResult,
        status_code=status.HTTP_200_OK,
        responses=_error_responses(),
        summary="Verify an EEG claim",
        description="Calls RagService.verify_claim while preserving claim-type semantics.",
        tags=["rag"],
    )
    async def verify_claim(
        payload: VerifyClaimRequest,
        request: Request,
        runtime: RuntimeDependency,
        _: AuthDependency,
    ) -> ClaimCheckResult:
        request.state.operation_id = payload.operation_id
        started = time.perf_counter()
        try:
            async with runtime.verification_semaphore:
                result = await runtime.service.verify_claim(
                    claim=payload.claim,
                    claim_type=payload.claim_type,
                    filters=payload.filters,
                    run_context=payload.run_context,
                    operation_id=payload.operation_id,
                )
        except Exception as exc:
            logger.error(
                "rag verify failed operation_id=%s route_path=/v1/verify-claim "
                "claim_length=%d claim_type=%s error_type=%s error_code=%s duration_ms=%d",
                payload.operation_id,
                len(payload.claim),
                payload.claim_type.value,
                type(exc).__name__,
                _exception_code(exc),
                round((time.perf_counter() - started) * 1000),
            )
            raise
        logger.info(
            "rag verify completed operation_id=%s route_path=/v1/verify-claim "
            "claim_length=%d claim_type=%s status=%s citations=%d warnings=%d "
            "duration_ms=%d http_status=200",
            result.operation_id,
            len(payload.claim),
            payload.claim_type.value,
            result.status.value,
            len(result.citations),
            len(result.warnings),
            round((time.perf_counter() - started) * 1000),
        )
        return result

    return application


app = create_app()
