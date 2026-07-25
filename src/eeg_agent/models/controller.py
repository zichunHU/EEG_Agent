"""Concurrency-safe runtime model selection for the local Web UI."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import SecretStr

from eeg_agent.domain import Observation, PlannerDecision, VerificationDecision

from .base import ModelClient, ModelContext
from .deepseek import DeepSeekModelClient
from .mock import MockModelClient
from .unconfigured import UnconfiguredDeepSeekClient


@dataclass(frozen=True, slots=True)
class RuntimeModelStatus:
    provider: str
    model: str
    base_url: str | None
    configured: bool
    has_api_key: bool
    temperature: float | None = None
    max_tokens: int | None = None
    persistence: str = "memory_only"

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


class ModelController:
    """Delegate model calls and atomically replace the active client between calls."""

    def __init__(
        self,
        client: ModelClient,
        status: RuntimeModelStatus,
        api_key: SecretStr | None = None,
    ) -> None:
        self._client = client
        self._status = status
        self._api_key = api_key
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

    async def configure_deepseek(
        self,
        *,
        base_url: str,
        api_key: SecretStr | None,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        retries: int,
    ) -> RuntimeModelStatus:
        supplied_key = api_key if api_key and api_key.get_secret_value() else None
        effective_key = supplied_key or self._api_key
        configured = effective_key is not None and bool(effective_key.get_secret_value())
        client: ModelClient
        if configured:
            assert effective_key is not None
            client = DeepSeekModelClient(
                base_url=base_url,
                api_key=effective_key,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                retries=retries,
            )
        else:
            client = UnconfiguredDeepSeekClient()
        status = RuntimeModelStatus(
            provider="deepseek",
            model=model,
            base_url=base_url,
            configured=configured,
            has_api_key=configured,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        await self._replace(client, status, effective_key if configured else None)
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
        await self._replace(client, status, None)
        return status

    async def _replace(
        self,
        client: ModelClient,
        status: RuntimeModelStatus,
        api_key: SecretStr | None,
    ) -> None:
        async with self._lock:
            previous = self._client
            self._client = client
            self._status = status
            self._api_key = api_key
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
