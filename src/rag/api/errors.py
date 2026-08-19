"""Stable exception-to-HTTP mappings with sanitized client messages."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.api.schemas import RagApiErrorDetail, RagApiErrorResponse
from rag.models import ErrorCode, RagError

logger = logging.getLogger("rag.api.errors")

_RAG_STATUS_BY_CODE: Mapping[str, int] = {
    ErrorCode.CONTEXT_INVALID.value: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ErrorCode.CHECKPOINT_INPUT_CHANGED.value: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ErrorCode.SOURCE_NOT_FOUND.value: status.HTTP_404_NOT_FOUND,
    ErrorCode.CHECKPOINT_NOT_FOUND.value: status.HTTP_404_NOT_FOUND,
    ErrorCode.CHECKPOINT_INVALID.value: status.HTTP_409_CONFLICT,
    ErrorCode.BUILD_GATE_FAILED.value: status.HTTP_409_CONFLICT,
    ErrorCode.CONFIG_MISSING.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.DEPENDENCY_MISSING.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.EMBEDDING_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.QDRANT_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.FTS_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.INDEX_NOT_READY.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.LLAMAINDEX_UNAVAILABLE.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.LLAMAINDEX_WORKFLOW_FAILED.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.LLAMAINDEX_GRAPH_FAILED.value: status.HTTP_503_SERVICE_UNAVAILABLE,
    ErrorCode.LLAMAINDEX_QUERY_ENGINE_FAILED.value: status.HTTP_503_SERVICE_UNAVAILABLE,
}

_PUBLIC_MESSAGES: Mapping[str, str] = {
    ErrorCode.CONTEXT_INVALID.value: "RAG request context is invalid",
    ErrorCode.CHECKPOINT_INPUT_CHANGED.value: "RAG checkpoint input has changed",
    ErrorCode.SOURCE_NOT_FOUND.value: "RAG source was not found",
    ErrorCode.CHECKPOINT_NOT_FOUND.value: "RAG checkpoint was not found",
    ErrorCode.CHECKPOINT_INVALID.value: "RAG checkpoint is invalid",
    ErrorCode.BUILD_GATE_FAILED.value: "RAG build quality gate failed",
    ErrorCode.CONFIG_MISSING.value: "RAG configuration is incomplete",
    ErrorCode.DEPENDENCY_MISSING.value: "A required RAG dependency is unavailable",
    ErrorCode.EMBEDDING_UNAVAILABLE.value: "RAG embedding service is unavailable",
    ErrorCode.QDRANT_UNAVAILABLE.value: "RAG vector store is unavailable",
    ErrorCode.FTS_UNAVAILABLE.value: "RAG text index is unavailable",
    ErrorCode.INDEX_NOT_READY.value: "RAG index is not ready",
    ErrorCode.LLAMAINDEX_UNAVAILABLE.value: "RAG graph runtime is unavailable",
    ErrorCode.LLAMAINDEX_WORKFLOW_FAILED.value: "RAG workflow execution failed",
    ErrorCode.LLAMAINDEX_GRAPH_FAILED.value: "RAG property graph execution failed",
    ErrorCode.LLAMAINDEX_QUERY_ENGINE_FAILED.value: "RAG answer synthesis failed",
}


def _operation_id(request: Request, body: Any | None = None) -> str | None:
    value = getattr(request.state, "operation_id", None)
    if isinstance(value, str):
        return value
    if isinstance(body, dict):
        candidate = body.get("operation_id")
        if isinstance(candidate, str) and len(candidate) <= 200:
            return candidate
    return None


def error_response(
    *,
    http_status: int,
    code: str,
    message: str,
    retryable: bool = False,
    operation_id: str | None = None,
) -> JSONResponse:
    payload = RagApiErrorResponse(
        error=RagApiErrorDetail(
            code=code,
            message=message,
            retryable=retryable,
            operation_id=operation_id,
        )
    )
    return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))


def register_exception_handlers(app: FastAPI) -> None:
    """Install all public exception mappings on an application instance."""

    @app.exception_handler(RagError)
    async def handle_rag_error(request: Request, exc: RagError) -> JSONResponse:
        code = str(exc.code)
        http_status = _RAG_STATUS_BY_CODE.get(code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        operation_id = _operation_id(request)
        logger.error(
            "rag request failed operation_id=%s error_code=%s retryable=%s",
            operation_id,
            code,
            exc.retryable,
        )
        return error_response(
            http_status=http_status,
            code=code,
            message=_PUBLIC_MESSAGES.get(code, "RAG request failed"),
            retryable=exc.retryable,
            operation_id=operation_id,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return error_response(
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code=ErrorCode.CONTEXT_INVALID.value,
            message="RAG request validation failed",
            operation_id=_operation_id(request, exc.body),
        )

    @app.exception_handler(ValidationError)
    async def handle_validation(request: Request, exc: ValidationError) -> JSONResponse:
        logger.warning("rag model validation failed error_type=%s", type(exc).__name__)
        return error_response(
            http_status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code=ErrorCode.CONTEXT_INVALID.value,
            message="RAG request validation failed",
            operation_id=_operation_id(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_by_status = {
            status.HTTP_401_UNAUTHORIZED: "RAG_AUTH_REQUIRED",
            status.HTTP_403_FORBIDDEN: "RAG_AUTH_INVALID",
            status.HTTP_404_NOT_FOUND: "RAG_ENDPOINT_NOT_FOUND",
            status.HTTP_413_CONTENT_TOO_LARGE: "RAG_REQUEST_TOO_LARGE",
        }
        message_by_status = {
            status.HTTP_401_UNAUTHORIZED: "RAG authentication token is required",
            status.HTTP_403_FORBIDDEN: "RAG authentication token is invalid",
            status.HTTP_404_NOT_FOUND: "RAG endpoint was not found",
            status.HTTP_413_CONTENT_TOO_LARGE: "RAG request body is too large",
        }
        return error_response(
            http_status=exc.status_code,
            code=code_by_status.get(exc.status_code, "RAG_HTTP_ERROR"),
            message=message_by_status.get(exc.status_code, "RAG HTTP request failed"),
            operation_id=_operation_id(request),
        )

    @app.exception_handler(TimeoutError)
    async def handle_timeout(request: Request, exc: TimeoutError) -> JSONResponse:
        logger.error("rag request timeout error_type=%s", type(exc).__name__)
        return error_response(
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="RAG_TIMEOUT",
            message="RAG request timed out",
            retryable=True,
            operation_id=_operation_id(request),
        )

    @app.exception_handler(OSError)
    async def handle_os_error(request: Request, exc: OSError) -> JSONResponse:
        logger.exception(
            "rag operating-system error operation_id=%s error_type=%s errno=%s "
            "winerror=%s filename=%s",
            _operation_id(request),
            type(exc).__name__,
            getattr(exc, "errno", None),
            getattr(exc, "winerror", None),
            getattr(exc, "filename", None),
        )
        return error_response(
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="RAG_IO_UNAVAILABLE",
            message="RAG dependency is unavailable",
            retryable=True,
            operation_id=_operation_id(request),
        )

    @app.exception_handler(RuntimeError)
    async def handle_runtime_error(request: Request, exc: RuntimeError) -> JSONResponse:
        logger.exception(
            "rag runtime error operation_id=%s error_type=%s",
            _operation_id(request),
            type(exc).__name__,
        )
        return error_response(
            http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="RAG_INTERNAL_ERROR",
            message="RAG request failed",
            operation_id=_operation_id(request),
        )

    @app.exception_handler(Exception)
    async def handle_unknown(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "rag unexpected failure operation_id=%s error_type=%s",
            _operation_id(request),
            type(exc).__name__,
        )
        return error_response(
            http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="RAG_INTERNAL_ERROR",
            message="RAG request failed",
            operation_id=_operation_id(request),
        )
