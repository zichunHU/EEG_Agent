"""Concurrency-safe runtime model selection for the local Web UI."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from typing import Any

from eeg_agent.domain import Observation, PlannerDecision, VerificationDecision

from .base import ModelClient, ModelContext, RagRetrievalDecision
from .mock import MockModelClient
from .openai_compatible import OpenAICompatibleModelClient
from .profiles import ModelProfile


@dataclass(frozen=True, slots=True)
class RuntimeModelStatus:
    provider: str
    model: str
    base_url: str | None
    configured: bool
    has_api_key: bool
    profile_id: str | None = None
    profile_name: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    persistence: str = "memory_only"
    input_modalities: tuple[str, ...] = ("text",)
    verified_input_modalities: tuple[str, ...] = ()

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


class ModelController:
    """Delegate model calls and atomically replace the active client between calls."""

    def __init__(
        self,
        client: ModelClient,
        status: RuntimeModelStatus,
    ) -> None:
        self._client = client
        self._status = status
        self._lock = asyncio.Lock()

    @classmethod
    def mock(cls, client: ModelClient | None = None) -> ModelController:
        return cls(
            client or MockModelClient(),
            RuntimeModelStatus(
                provider="mock",
                model="mock",
                base_url=None,
                configured=True,
                has_api_key=False,
            ),
        )

    @property
    def status(self) -> RuntimeModelStatus:
        return self._status

    async def activate(self, profile: ModelProfile | None) -> RuntimeModelStatus:
        if profile is None:
            return await self.reset()
        client = OpenAICompatibleModelClient(
            base_url=profile.base_url,
            api_key=profile.api_key,
            model=profile.model,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            timeout_seconds=profile.timeout_seconds,
            retries=profile.retries,
        )
        status = RuntimeModelStatus(
            provider="openai_compatible",
            model=profile.model,
            base_url=profile.base_url,
            configured=True,
            has_api_key=profile.has_api_key,
            profile_id=profile.profile_id,
            profile_name=profile.name,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            persistence="local_file",
            input_modalities=tuple(sorted(profile.input_modalities)),
            verified_input_modalities=tuple(sorted(profile.verified_modalities)),
        )
        await self._replace(client, status)
        return status

    async def reset(self) -> RuntimeModelStatus:
        client = MockModelClient()
        status = RuntimeModelStatus(
            provider="mock",
            model="mock",
            base_url=None,
            configured=True,
            has_api_key=False,
        )
        await self._replace(client, status)
        return status

    async def _replace(
        self,
        client: ModelClient,
        status: RuntimeModelStatus,
    ) -> None:
        async with self._lock:
            previous = self._client
            self._client = client
            self._status = status
            await previous.close()

    async def plan(self, context: ModelContext) -> PlannerDecision:
        async with self._lock:
            return await self._client.plan(context)

    async def plan_rag_retrieval(
        self,
        context: ModelContext,
        *,
        max_queries_remaining: int,
        retrieval_required: bool,
        excluded_queries: list[str] | None = None,
    ) -> RagRetrievalDecision:
        async with self._lock:
            return await self._client.plan_rag_retrieval(
                context,
                max_queries_remaining=max_queries_remaining,
                retrieval_required=retrieval_required,
                excluded_queries=excluded_queries,
            )

    async def verify(
        self,
        context: ModelContext,
        decision: PlannerDecision,
        observation: Observation | None,
    ) -> VerificationDecision:
        async with self._lock:
            return await self._client.verify(context, decision, observation)

    async def close(self) -> None:
        async with self._lock:
            await self._client.close()
