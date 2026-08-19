"""Contracts for local assertion supplementation backends."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class AssertionSupplementRequest(BaseModel):
    passage_id: str
    passage_text: str
    known_entities: list[dict[str, Any]] = Field(default_factory=list)
    rule_assertions: list[dict[str, Any]] = Field(default_factory=list)
    missing_predicates: list[str] = Field(default_factory=list)
    supplement_reasons: list[str] = Field(default_factory=list)


class AssertionModelBackend(Protocol):
    @property
    def version(self) -> str: ...

    async def extract_batch(
        self, requests: list[AssertionSupplementRequest]
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def close(self) -> None: ...
