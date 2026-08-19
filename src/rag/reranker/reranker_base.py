"""Reranker backend contract."""

from __future__ import annotations

from typing import Protocol


class RerankerBackend(Protocol):
    @property
    def version(self) -> str: ...

    async def score(self, query: str, documents: list[str]) -> list[float]: ...
