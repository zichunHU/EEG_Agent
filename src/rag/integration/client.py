"""Transport-neutral, time-bounded clients used by Harness RAG tools."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

from rag.models import CONTRACT_VERSION, ClaimCheckResult, EvidenceBundle, RagStatus


class RagClientError(RuntimeError):
    """Sanitized RAG transport or contract failure visible to ToolExecutor."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        operation_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.operation_id = operation_id


class RagClient(Protocol):
    """Small read-only contract consumed by the Harness tool adapters."""

    async def retrieve(
        self,
        *,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
        retrieval_strategy: str = "fast",
    ) -> dict[str, Any]: ...

    async def verify_claim(
        self,
        *,
        claim: str,
        claim_type: str,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
    ) -> dict[str, Any]: ...

    async def status(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class _BoundedClient:
    def __init__(self, *, timeout_seconds: float, max_concurrency: int) -> None:
        self._timeout_seconds = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded(self, operation: Any) -> Any:
        async with self._semaphore:
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    return await operation
            except TimeoutError as exc:
                raise RagClientError(
                    f"RAG operation exceeded {self._timeout_seconds:g} seconds"
                ) from exc

    @staticmethod
    def _validate_contract(payload: dict[str, Any], model: type[Any]) -> dict[str, Any]:
        try:
            validated = model.model_validate(payload)
        except Exception as exc:  # Pydantic details are intentionally hidden from secrets.
            raise RagClientError(f"RAG response contract validation failed: {exc}") from exc
        if getattr(validated, "contract_version", None) != CONTRACT_VERSION:
            raise RagClientError(
                f"Unsupported RAG contract version: {getattr(validated, 'contract_version', None)}"
            )
        return validated.model_dump(mode="json")


class LocalRagClient(_BoundedClient):
    """Lazy in-process adapter around ``RagService``.

    Heavy RAG dependencies and index connections are not constructed during
    Harness startup.  The service is created only after the Planner actually
    selects a RAG tool.
    """

    def __init__(self, *, timeout_seconds: float, max_concurrency: int) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_concurrency=max_concurrency,
        )
        self._service: Any | None = None
        self._service_lock = asyncio.Lock()

    async def _get_service(self) -> Any:
        if self._service is not None:
            return self._service
        async with self._service_lock:
            if self._service is None:
                try:
                    from rag.service import RagService

                    # Constructor work can include loading configuration and local
                    # model/index adapters. Run it off the event loop; the caller
                    # wraps this method in the same semaphore and wall-clock
                    # timeout as the actual retrieval operation.
                    self._service = await asyncio.to_thread(RagService)
                except Exception as exc:
                    raise RagClientError(f"Unable to initialize local RAG service: {exc}") from exc
        return self._service

    async def retrieve(
        self,
        *,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
        retrieval_strategy: str = "fast",
    ) -> dict[str, Any]:
        async def operation() -> Any:
            service = await self._get_service()
            return await service.retrieve(
                query=query,
                top_k=top_k,
                filters=filters,
                run_context=run_context,
                operation_id=operation_id,
                retrieval_strategy=retrieval_strategy,
            )

        try:
            result = await self._bounded(operation())
        except RagClientError:
            raise
        except Exception as exc:
            raise RagClientError(f"Local RAG retrieval failed: {exc}") from exc
        return self._validate_contract(result.model_dump(mode="json"), EvidenceBundle)

    async def verify_claim(
        self,
        *,
        claim: str,
        claim_type: str,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
    ) -> dict[str, Any]:
        async def operation() -> Any:
            service = await self._get_service()
            return await service.verify_claim(
                claim=claim,
                claim_type=claim_type,
                filters=filters,
                run_context=run_context,
                operation_id=operation_id,
            )

        try:
            result = await self._bounded(operation())
        except RagClientError:
            raise
        except Exception as exc:
            raise RagClientError(f"Local RAG claim verification failed: {exc}") from exc
        return self._validate_contract(result.model_dump(mode="json"), ClaimCheckResult)

    async def status(self) -> dict[str, Any]:
        async def operation() -> Any:
            service = await self._get_service()
            return await service.status()

        try:
            result = await self._bounded(operation())
        except RagClientError:
            raise
        except Exception as exc:
            raise RagClientError(f"Local RAG status check failed: {exc}") from exc
        return RagStatus.model_validate(result).model_dump(mode="json")

    async def close(self) -> None:
        if self._service is not None:
            await self._service.close()
            self._service = None


class HttpRagClient(_BoundedClient):
    """Read-only HTTP adapter for a separately deployed RAG sidecar."""

    def __init__(
        self,
        *,
        base_url: str,
        token: SecretStr | None,
        timeout_seconds: float,
        max_concurrency: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_concurrency=max_concurrency,
        )
        headers: dict[str, str] = {}
        if token is not None:
            headers["X-RAG-Token"] = token.get_secret_value()
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_seconds,
            trust_env=False,
        )
        if client is not None and headers:
            self._client.headers.update(headers)
        self._owns_client = client is None

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = await self._bounded(self._client.request(method, path, **kwargs))
            response.raise_for_status()
            payload = response.json()
        except RagClientError:
            raise
        except httpx.HTTPStatusError as exc:
            detail = ""
            error_code: str | None = None
            retryable = False
            operation_id: str | None = None
            try:
                body = exc.response.json()
                error = body.get("error", {}) if isinstance(body, dict) else {}
                detail = str(error.get("message") or "")[:500]
                raw_code = error.get("code")
                error_code = str(raw_code)[:100] if raw_code else None
                retryable = bool(error.get("retryable", False))
                raw_operation_id = error.get("operation_id")
                operation_id = str(raw_operation_id)[:200] if raw_operation_id else None
            except (ValueError, TypeError, AttributeError):
                detail = ""
                error_code = None
                retryable = False
                operation_id = None
            code_prefix = f" [{error_code}]" if error_code else ""
            suffix = f": {detail}" if detail else ""
            raise RagClientError(
                f"RAG HTTP {exc.response.status_code}{code_prefix} for {path}{suffix}",
                code=error_code,
                status_code=exc.response.status_code,
                retryable=retryable,
                operation_id=operation_id,
            ) from exc
        except httpx.HTTPError as exc:
            raise RagClientError(f"RAG HTTP request failed for {path}: {exc}") from exc
        except (ValueError, TypeError) as exc:
            raise RagClientError(f"RAG HTTP response was not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise RagClientError("RAG HTTP response must be a JSON object")
        return payload

    async def retrieve(
        self,
        *,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
        retrieval_strategy: str = "fast",
    ) -> dict[str, Any]:
        payload = await self._request(
            "POST",
            "/v1/retrieve",
            json={
                "contract_version": CONTRACT_VERSION,
                "operation_id": operation_id,
                "query": query,
                "top_k": top_k,
                "filters": filters,
                "run_context": run_context,
                "retrieval_strategy": retrieval_strategy,
                "resume": False,
            },
        )
        return self._validate_contract(payload, EvidenceBundle)

    async def verify_claim(
        self,
        *,
        claim: str,
        claim_type: str,
        filters: dict[str, Any] | None,
        run_context: dict[str, Any] | None,
        operation_id: str,
    ) -> dict[str, Any]:
        payload = await self._request(
            "POST",
            "/v1/verify-claim",
            json={
                "contract_version": CONTRACT_VERSION,
                "operation_id": operation_id,
                "claim": claim,
                "claim_type": claim_type,
                "filters": filters,
                "run_context": run_context,
            },
        )
        return self._validate_contract(payload, ClaimCheckResult)

    async def status(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/status")

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def build_rag_client(settings: Any) -> RagClient | None:
    """Create the configured client without initializing the local RAG index."""

    if not settings.rag_enabled:
        return None
    if settings.rag_transport == "http":
        return HttpRagClient(
            base_url=settings.rag_api_base_url,
            token=settings.rag_api_shared_token,
            timeout_seconds=settings.rag_timeout_seconds,
            max_concurrency=settings.rag_max_concurrent_calls,
        )
    return LocalRagClient(
        timeout_seconds=settings.rag_timeout_seconds,
        max_concurrency=settings.rag_max_concurrent_calls,
    )
