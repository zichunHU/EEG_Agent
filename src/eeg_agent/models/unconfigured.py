"""Explicit failure client used when production model credentials are absent."""

from __future__ import annotations

from eeg_agent.domain import Observation, PlannerDecision, VerificationDecision

from .base import ModelContext
from .openai_compatible import ModelClientError


class UnconfiguredDeepSeekClient:
    """Fail loudly instead of silently falling back to a simulated model."""

    _message = (
        "DeepSeek is not configured. Set DEEPSEEK_API_KEY (and optionally BASE_URL and "
        "MODEL_NAME) in .env, then restart the backend or save the model configuration."
    )

    async def plan(self, context: ModelContext) -> PlannerDecision:
        del context
        raise ModelClientError(self._message)

    async def verify(
        self,
        context: ModelContext,
        decision: PlannerDecision,
        observation: Observation | None,
    ) -> VerificationDecision:
        del context, decision, observation
        raise ModelClientError(self._message)

    async def close(self) -> None:
        return None
