"""Local bge-reranker-v2-m3 backend with adaptive OOM batching."""

from __future__ import annotations

import asyncio
from typing import Any

from rag.config import RagSettings
from rag.models import ErrorCode, RagError


class BgeV2M3RerankerBackend:
    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self._model: Any | None = None
        self._load_lock = asyncio.Lock()
        self._score_lock = asyncio.Lock()

    @property
    def version(self) -> str:
        return (
            f"{self.settings.reranker_model_path}"
            f"|max={self.settings.reranker_max_length}"
            f"|fp16={int(self.settings.reranker_use_fp16)}"
        )

    async def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = await self._get_model()
        async with self._score_lock:
            return await asyncio.to_thread(self._score_with_retry, model, query, documents)

    async def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from FlagEmbedding import FlagReranker
            except ModuleNotFoundError as exc:
                raise RagError(
                    ErrorCode.DEPENDENCY_MISSING,
                    "FlagEmbedding is required for the local BGE reranker",
                ) from exc
            device = self._select_device()
            try:
                self._model = await asyncio.to_thread(
                    FlagReranker,
                    self.settings.reranker_model_path,
                    use_fp16=self.settings.reranker_use_fp16 and device != "cpu",
                    devices=device,
                )
            except (RuntimeError, OSError, TypeError, ValueError) as exc:
                raise RagError(ErrorCode.RERANK_DEGRADED, "failed to load local BGE reranker") from exc
            return self._model

    def _select_device(self) -> str:
        requested = self.settings.reranker_device.strip() or "cpu"
        if not requested.startswith("cuda"):
            return requested
        try:
            import torch
        except ModuleNotFoundError:
            return "cpu"
        return requested if torch.cuda.is_available() else "cpu"

    def _score_with_retry(self, model: Any, query: str, documents: list[str]) -> list[float]:
        batch_size = min(self.settings.reranker_batch_size, max(1, len(documents)))
        pairs = [[query, document] for document in documents]
        while True:
            try:
                scores = model.compute_score(
                    pairs,
                    batch_size=batch_size,
                    max_length=self.settings.reranker_max_length,
                    normalize=True,
                )
                if isinstance(scores, (int, float)):
                    scores = [scores]
                result = [float(score) for score in scores]
                if len(result) != len(documents):
                    raise ValueError("reranker score count mismatch")
                return result
            except RuntimeError as exc:
                if batch_size <= 1 or "out of memory" not in str(exc).casefold():
                    raise RagError(ErrorCode.RERANK_DEGRADED, "local BGE reranker failed") from exc
                batch_size = max(1, batch_size // 2)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ModuleNotFoundError:
                    pass
            except (TypeError, ValueError, IndexError) as exc:
                raise RagError(ErrorCode.RERANK_DEGRADED, "local BGE reranker returned invalid scores") from exc
