"""DeepSeek V4 provider built on its OpenAI-compatible chat-completions API."""

from __future__ import annotations

import httpx
from pydantic import SecretStr

from .openai_compatible import OpenAICompatibleModelClient


class DeepSeekModelClient(OpenAICompatibleModelClient):
    """Concrete DeepSeek provider.

    The endpoint remains OpenAI-compatible, but naming the provider explicitly
    keeps the production path, status APIs, and audit events unambiguous.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        retries: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            retries=retries,
            client=client,
        )
