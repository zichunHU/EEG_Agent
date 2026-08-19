"""Qwen OpenAI-compatible dense embedding backend."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import httpx

from rag.config import RagSettings
from rag.models import EmbeddingBatch, ErrorCode, QueryEmbedding, RagError


class QwenApiEmbeddingBackend:
    """Call text-embedding-v4 and return fixed-dimension dense vectors.

    The backend intentionally does not synthesize sparse vectors. Lexical recall
    is handled by SQLite FTS, while Qdrant stores only the dense vector space.
    """

    def __init__(
        self,
        settings: RagSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    @property
    def version(self) -> str:
        return (
            f"{self.settings.embedding_model}"
            f"|dim={self.settings.embedding_dimension}"
            f"|format={self.settings.embedding_encoding_format}"
        )

    async def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(
                dense_vectors=[],
                sparse_vectors=[],
                model_version=self.version,
                dimension=0,
            )
        endpoint = self.settings.embedding_endpoint
        if not endpoint:
            raise RagError(
                ErrorCode.EMBEDDING_UNAVAILABLE,
                "Qwen embedding endpoint is not configured",
            )

        batch_size = self._resolved_batch_size()
        batches = [
            texts[offset : offset + batch_size]
            for offset in range(0, len(texts), batch_size)
        ]
        semaphore = asyncio.Semaphore(self.settings.embedding_api_concurrency)
        timeout = httpx.Timeout(self.settings.embedding_timeout_seconds)
        async with httpx.AsyncClient(
            timeout=timeout,
            transport=self._transport,
        ) as client:
            tasks = [
                self._encode_batch(client, endpoint, batch, semaphore)
                for batch in batches
            ]
            batch_vectors = await asyncio.gather(*tasks)

        vectors = [vector for batch in batch_vectors for vector in batch]
        self._validate_vectors(vectors, expected=len(texts))
        return EmbeddingBatch(
            dense_vectors=vectors,
            sparse_vectors=[],
            model_version=self.version,
            dimension=self.settings.embedding_dimension,
        )

    async def encode_query(self, text: str) -> QueryEmbedding:
        batch = await self.encode_documents([text])
        if not batch.dense_vectors:
            raise RagError(ErrorCode.EMBEDDING_UNAVAILABLE, "empty query embedding")
        return QueryEmbedding(
            dense_vector=batch.dense_vectors[0],
            model_version=batch.model_version,
            dimension=batch.dimension,
        )

    async def _encode_batch(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        texts: list[str],
        semaphore: asyncio.Semaphore,
    ) -> list[list[float]]:
        request = {
            "model": self.settings.embedding_model,
            "input": texts,
            "dimensions": self.settings.embedding_dimension,
            "encoding_format": self.settings.embedding_encoding_format,
        }
        headers = {"Content-Type": "application/json"}
        if self.settings.embedding_api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.embedding_api_key.get_secret_value()}"
            )

        last_error: Exception | None = None
        async with semaphore:
            for attempt in range(1, self.settings.embedding_retries + 1):
                response: httpx.Response | None = None
                try:
                    response = await client.post(endpoint, headers=headers, json=request)
                    if response.status_code in {401, 403}:
                        raise RagError(
                            ErrorCode.EMBEDDING_UNAVAILABLE,
                            "Qwen embedding authentication failed",
                        )
                    if 400 <= response.status_code < 500 and response.status_code not in {
                        408,
                        429,
                    }:
                        raise RagError(
                            ErrorCode.EMBEDDING_UNAVAILABLE,
                            (
                                "Qwen embedding request was rejected: "
                                f"status={response.status_code}; body={response.text[:500]}"
                            ),
                        )
                    response.raise_for_status()
                    return self._parse_vectors(response.json(), expected=len(texts))
                except RagError:
                    raise
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    last_error = exc
                    if attempt < self.settings.embedding_retries:
                        await asyncio.sleep(self._retry_delay(attempt, response=response))

        raise RagError(
            ErrorCode.EMBEDDING_UNAVAILABLE,
            "Qwen embedding API request failed after retries",
            retryable=True,
        ) from last_error

    def _parse_vectors(self, payload: Any, *, expected: int) -> list[list[float]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("embedding response missing data list")
        indexed: list[tuple[int, list[float]]] = []
        for fallback_index, item in enumerate(payload["data"]):
            embedding = item.get("embedding") if isinstance(item, dict) else None
            if (
                not isinstance(item, dict)
                or not isinstance(embedding, Sequence)
                or isinstance(embedding, (str, bytes))
            ):
                raise ValueError("embedding response item is invalid")
            index = int(item.get("index", fallback_index))
            vector = [float(value) for value in embedding]
            indexed.append((index, vector))
        indexed.sort(key=lambda item: item[0])
        vectors = [vector for _, vector in indexed]
        self._validate_vectors(vectors, expected=expected)
        return vectors

    def _validate_vectors(self, vectors: list[list[float]], *, expected: int) -> None:
        if len(vectors) != expected:
            raise RagError(
                ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                "embedding response count mismatch",
            )
        dimensions = {len(vector) for vector in vectors}
        if dimensions != {self.settings.embedding_dimension}:
            raise RagError(
                ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                (
                    "Qwen embedding dimension mismatch: "
                    f"expected={self.settings.embedding_dimension}; got={sorted(dimensions)}"
                ),
            )

    def _resolved_batch_size(self) -> int:
        # text-embedding-v3/v4 accept at most 10 strings in one list request.
        if self.settings.embedding_model in {"text-embedding-v3", "text-embedding-v4"}:
            return min(10, self.settings.embedding_batch_size)
        return self.settings.embedding_batch_size

    @staticmethod
    def _retry_delay(attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(max(float(retry_after), 0.0), 30.0)
                except ValueError:
                    pass
        return float(min(2 ** (attempt - 1), 8))
