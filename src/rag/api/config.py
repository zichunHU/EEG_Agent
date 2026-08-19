"""Environment-backed settings for the RAG HTTP sidecar."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagApiSettings(BaseSettings):
    """Settings isolated from the core ``RagSettings`` namespace."""

    model_config = SettingsConfigDict(
        env_prefix="EEG_AGENT_RAG_API_",
        env_file=".env",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8020, ge=1, le=65535)

    authentication_mode: Literal["disabled", "shared_token"] = "shared_token"
    shared_token: SecretStr | None = None

    max_concurrent_retrievals: int = Field(default=2, ge=1, le=16)
    max_concurrent_verifications: int = Field(default=2, ge=1, le=16)
    request_body_limit_bytes: int = Field(
        default=1 * 1024 * 1024,
        ge=1024,
        le=10 * 1024 * 1024,
    )

    log_level: str = "INFO"
    expose_doctor_endpoint: bool = True
    expose_openapi: bool = True

    startup_check_status: bool = True
    startup_fail_if_index_not_ready: bool = False


@lru_cache
def get_api_settings() -> RagApiSettings:
    """Load and cache process-wide API settings."""

    return RagApiSettings()
