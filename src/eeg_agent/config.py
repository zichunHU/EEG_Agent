"""Application configuration loaded from environment variables."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def discover_matlab_executable() -> Path:
    """Resolve MATLAB from the current platform's PATH when it is not configured."""

    discovered = shutil.which("matlab")
    return Path(discovered) if discovered else Path("matlab")


class Settings(BaseSettings):
    """Runtime settings for the local, single-user harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EEG_AGENT_",
        extra="ignore",
        populate_by_name=True,
    )

    # ``deepseek`` remains accepted only so an existing .env can be imported
    # once into the provider-neutral profile store.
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
    model_temperature: float = Field(default=0.2, ge=0, le=2)
    model_max_tokens: int = Field(default=8_000, ge=1, le=384_000)
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    model_retries: int = Field(default=3, ge=1, le=10)

    # RAG is disabled by default and exposed to the Planner as optional read-only
    # tools. Local mode lazily initializes src/rag only after a tool is selected;
    # HTTP mode calls the bundled read-only sidecar contract.
    rag_enabled: bool = False
    rag_transport: Literal["local", "http"] = "local"
    rag_api_base_url: str = "http://127.0.0.1:8020"
    rag_api_shared_token: SecretStr | None = None
    rag_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    rag_max_concurrent_calls: int = Field(default=1, ge=1, le=8)
    rag_max_calls_per_run: int = Field(default=10, ge=1, le=10)
    rag_default_top_k: int = Field(default=3, ge=1, le=12)
    rag_max_top_k: int = Field(default=12, ge=1, le=12)
    rag_observation_passages: int = Field(default=3, ge=1, le=12)
    # Maximum number of LLM-selected post-analysis retrievals allowed at the report boundary.
    # The LLM may stop earlier when the important evidence gaps are already covered.
    rag_report_query_limit: int = Field(default=3, ge=1, le=6)

    data_dir: Path = Path(".data")
    host: Literal["127.0.0.1", "localhost"] = "127.0.0.1"
    port: int = Field(default=8010, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_bytes: int = Field(default=1_073_741_824, gt=0)
    max_run_upload_bytes: int = Field(default=5_368_709_120, gt=0)
    eeg_max_window_seconds: float = Field(default=60.0, gt=0, le=600)
    eeg_max_response_values: int = Field(default=5_000_000, gt=0)
    sse_heartbeat_seconds: float = Field(default=15.0, gt=0)
    sse_poll_seconds: float = Field(default=0.25, gt=0)
    matlab_executable: Path = Field(default_factory=discover_matlab_executable)
    eeglab_root: Path | None = None
    clean_rawdata_root: Path | None = None
    matlab_timeout_seconds: float = Field(default=120.0, gt=0)
    ica_resample_rate: float = Field(
        default=250.0,
        gt=0,
        validation_alias=AliasChoices(
            "ICA_RESAMPLE_RATE",
            "EEG_AGENT_ICA_RESAMPLE_RATE",
        ),
    )
    paradigms_dir: Path = PROJECT_ROOT / "config" / "paradigms"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "eeg_agent.db"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def model_profiles_path(self) -> Path:
        return self.data_dir / "model-profiles.json"

    @property
    def parsed_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def skills_dir(self) -> Path:
        return PROJECT_ROOT / "skills"

    @property
    def frontend_dist(self) -> Path:
        return PROJECT_ROOT / "frontend" / "dist"

    @property
    def matlab_scripts_dir(self) -> Path:
        return PROJECT_ROOT / "matlab"


@lru_cache
def get_settings() -> Settings:
    return Settings()
