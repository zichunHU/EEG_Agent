"""Production BGE-M3 dense and learned-sparse embedding backend."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from rag.config import RagSettings
from rag.models import (
    EmbeddingBatch,
    ErrorCode,
    QueryEmbedding,
    RagError,
    SparseEmbedding,
)


class BgeM3EmbeddingBackend:
    """Load BGE-M3 once and produce dense/sparse vectors in the same model pass."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self._model: Any | None = None
        self._load_lock = asyncio.Lock()
        self._encode_lock = asyncio.Lock()
        self._resolved_device: str | None = None

    @property
    def version(self) -> str:
        return (
            f"{self.settings.embedding_model_path}"
            f"|max={self.settings.embedding_max_length}"
            f"|fp16={int(self.settings.embedding_use_fp16)}"
        )

    async def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(
                dense_vectors=[],
                sparse_vectors=[],
                model_version=self.version,
                dimension=0,
            )
        model = await self._get_model()
        async with self._encode_lock:
            dense, sparse = await asyncio.to_thread(self._encode_with_retry, model, texts)
        dimension = len(dense[0]) if dense else 0
        return EmbeddingBatch(
            dense_vectors=dense,
            sparse_vectors=sparse,
            model_version=self.version,
            dimension=dimension,
        )

    async def encode_query(self, text: str) -> QueryEmbedding:
        batch = await self.encode_documents([text])
        if not batch.dense_vectors:
            raise RagError(ErrorCode.EMBEDDING_UNAVAILABLE, "empty query embedding")
        return QueryEmbedding(
            dense_vector=batch.dense_vectors[0],
            sparse_vector=batch.sparse_vectors[0],
            model_version=batch.model_version,
            dimension=batch.dimension,
        )

    async def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from FlagEmbedding import BGEM3FlagModel
            except ModuleNotFoundError as exc:
                raise RagError(
                    ErrorCode.DEPENDENCY_MISSING,
                    "FlagEmbedding is required for the BGE-M3 backend",
                ) from exc
            device = self._select_device()
            try:
                self._model = await asyncio.to_thread(
                    BGEM3FlagModel,
                    self.settings.embedding_model_path,
                    use_fp16=self.settings.embedding_use_fp16 and device != "cpu",
                    devices=device,
                )
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                raise RagError(
                    ErrorCode.EMBEDDING_UNAVAILABLE,
                    f"failed to load BGE-M3 from {self.settings.embedding_model_path}",
                    retryable=True,
                ) from exc
            self._resolved_device = device
            return self._model

    def _select_device(self) -> str:
        requested = self.settings.embedding_device.strip() or "cpu"
        if not requested.startswith("cuda"):
            return requested
        try:
            import torch
        except ModuleNotFoundError:
            return "cpu"
        return requested if torch.cuda.is_available() else "cpu"

    def _encode_with_retry(
        self,
        model: Any,
        texts: list[str],
    ) -> tuple[list[list[float]], list[SparseEmbedding]]:
        batch_size = min(self.settings.embedding_batch_size, max(1, len(texts)))
        while True:
            try:
                encoded = model.encode(
                    texts,
                    batch_size=batch_size,
                    max_length=self.settings.embedding_max_length,
                    return_dense=self.settings.embedding_dense_enabled,
                    return_sparse=self.settings.embedding_sparse_enabled,
                    return_colbert_vecs=False,
                )
                return self._parse(encoded, expected=len(texts))
            except RuntimeError as exc:
                if batch_size <= 1 or not self._is_oom(exc):
                    raise RagError(
                        ErrorCode.EMBEDDING_UNAVAILABLE,
                        "local BGE-M3 encoding failed",
                        retryable=self._is_oom(exc),
                    ) from exc
                batch_size = max(1, batch_size // 2)
                self._empty_cuda_cache()
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise RagError(
                    ErrorCode.EMBEDDING_UNAVAILABLE,
                    "BGE-M3 returned an invalid embedding payload",
                ) from exc

    def _parse(
        self,
        encoded: Mapping[str, Any],
        *,
        expected: int,
    ) -> tuple[list[list[float]], list[SparseEmbedding]]:
        raw_dense = encoded.get("dense_vecs")
        if raw_dense is None:
            if self.settings.embedding_dense_enabled:
                raise ValueError("dense_vecs missing")
            dense = [[] for _ in range(expected)]
        else:
            dense = [[float(value) for value in vector] for vector in raw_dense]
        if len(dense) != expected:
            raise ValueError("dense embedding count mismatch")
        dimensions = {len(vector) for vector in dense}
        if self.settings.embedding_dense_enabled and (len(dimensions) != 1 or 0 in dimensions):
            raise ValueError("dense embedding dimensions are inconsistent")

        raw_sparse = encoded.get("lexical_weights", encoded.get("sparse_vecs"))
        if raw_sparse is None:
            sparse = [SparseEmbedding() for _ in range(expected)]
        else:
            sparse = [self._sparse_vector(item) for item in raw_sparse]
        if len(sparse) != expected:
            raise ValueError("sparse embedding count mismatch")
        return dense, sparse

    @staticmethod
    def _sparse_vector(value: Any) -> SparseEmbedding:
        pairs: list[tuple[int, float]] = []
        if isinstance(value, Mapping):
            for key, weight in value.items():
                pairs.append((int(key), float(weight)))
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for item in value:
                if isinstance(item, Mapping):
                    index = item.get("index", item.get("id"))
                    weight = item.get("value", item.get("weight"))
                    if index is not None and weight is not None:
                        pairs.append((int(index), float(weight)))
                elif isinstance(item, Sequence) and len(item) == 2:
                    pairs.append((int(item[0]), float(item[1])))
        merged: dict[int, float] = {}
        for index, weight in pairs:
            if weight != 0.0:
                merged[index] = max(weight, merged.get(index, float("-inf")))
        ordered = sorted(merged.items())
        return SparseEmbedding(
            indices=[item[0] for item in ordered],
            values=[item[1] for item in ordered],
        )

    @staticmethod
    def _is_oom(error: RuntimeError) -> bool:
        message = str(error).casefold()
        return "out of memory" in message or "cuda error" in message

    @staticmethod
    def _empty_cuda_cache() -> None:
        try:
            import torch
        except ModuleNotFoundError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
