"""Shared-token authentication for protected RAG endpoints."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from rag.api.config import RagApiSettings, get_api_settings


def _configured_shared_token(settings: RagApiSettings) -> str | None:
    secret = settings.shared_token
    if secret is None:
        return None
    value = secret.get_secret_value().strip()
    return value or None


def validate_auth_configuration(settings: RagApiSettings) -> None:
    """Fail startup when shared-token mode has no non-empty secret."""

    if (
        settings.authentication_mode == "shared_token"
        and _configured_shared_token(settings) is None
    ):
        raise RuntimeError("RAG API shared token is required in shared_token mode")


async def require_rag_token(
    settings: Annotated[RagApiSettings, Depends(get_api_settings)],
    x_rag_token: Annotated[str | None, Header(alias="X-RAG-Token")] = None,
) -> None:
    """Validate the shared token using a constant-time comparison."""

    if settings.authentication_mode == "disabled":
        return

    expected_secret = _configured_shared_token(settings)
    if expected_secret is None:
        raise RuntimeError("RAG API shared token is required in shared_token mode")
    if x_rag_token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="RAG authentication token is required",
        )
    if not secrets.compare_digest(x_rag_token, expected_secret):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="RAG authentication token is invalid",
        )
