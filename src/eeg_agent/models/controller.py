"""Concurrency-safe runtime model selection for the local Web UI."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import SecretStr

from eeg_agent.domain import Observation, PlannerDecision, VerificationDecision

from .base import ModelClient, ModelContext
from .mock import MockModelClient
from .openai_compatible import OpenAICompatibleModelClient


@dataclass(frozen=True, slots=True)
class RuntimeModelStatus:
    provider: str
    model: str
    base_url: str | None
    configured: bool
    has_api_key: bool
    persistence: str = "memory_only"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


class ModelController:
    """Delegate model calls and atomically replace the active client between calls."""

    def __init__(self, client: ModelClient, status: RuntimeModelStatus) -> None:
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

    async def configure_openai_compatible(
        self,
        *,
        base_url: str,
        api_key: SecretStr | None,
        model: str,
        timeout_seconds: float,
        retries: int,
    ) -> RuntimeModelStatus:
        client = OpenAICompatibleModelClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            retries=retries,
        )
        status = RuntimeModelStatus(
            provider="openai_compatible",
            model=model,
            base_url=base_url,
            configured=True,
            has_api_key=api_key is not None and bool(api_key.get_secret_value()),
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

    async def _replace(self, client: ModelClient, status: RuntimeModelStatus) -> None:
        async with self._lock:
            previous = self._client
            self._client = client
            self._status = status
            await previous.close()

    async def plan(self, context: ModelContext) -> PlannerDecision:
        async with self._lock:
            return await self._client.plan(context)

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
