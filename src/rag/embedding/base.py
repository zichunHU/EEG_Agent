"""Backend contracts for dense and learned-sparse embeddings."""

from __future__ import annotations

from typing import Protocol

from rag.models import EmbeddingBatch, QueryEmbedding


class EmbeddingBackend(Protocol):
    """Embedding implementation hidden from repositories and retrievers."""

    @property
    def version(self) -> str: ...

    async def encode_documents(self, texts: list[str]) -> EmbeddingBatch: ...

    async def encode_query(self, text: str) -> QueryEmbedding: ...
