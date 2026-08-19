"""Compatibility settings for RAG-only and full EEG Agent deployments.

The complete EEG Agent project provides :class:`eeg_agent.config.Settings`.
The RAG-only source package can also be executed independently, so this module
supplies the minimal synthesis settings when ``eeg_agent`` is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AgentModelSettings(Protocol):
    model_provider: str
    model_base_url: str
    model_api_key: SecretStr | None
    model_name: str
    model_timeout_seconds: float
    model_retries: int


class StandaloneAgentSettings(BaseSettings):
    """Minimal ``EEG_AGENT_*`` model settings used by the RAG-only package."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="EEG_AGENT_",
        extra="ignore",
        populate_by_name=True,
    )

    model_provider: Literal["mock", "openai_compatible", "deepseek"] = "mock"
    model_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("BASE_URL", "EEG_AGENT_MODEL_BASE_URL"),
    )
    model_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEPSEEK_API_KEY", "EEG_AGENT_MODEL_API_KEY"),
    )
    model_name: str = Field(
        default="gpt-4.1-mini",
        validation_alias=AliasChoices("MODEL_NAME", "EEG_AGENT_MODEL_NAME"),
    )
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    model_retries: int = Field(default=3, ge=1, le=10)


def load_agent_settings() -> AgentModelSettings:
    """Load the full harness settings when available, otherwise the RAG subset."""

    try:
        from eeg_agent.config import Settings
    except ModuleNotFoundError:
        return StandaloneAgentSettings()
    return Settings()
