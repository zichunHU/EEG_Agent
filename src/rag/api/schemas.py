"""Strict public request and sidecar-only response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag.models import ClaimType, RetrievalFilters, RunAnalysisContext


class ApiModel(BaseModel):
    """Strict base class for HTTP-specific contracts."""

    model_config = ConfigDict(extra="forbid")


class RetrieveRequest(ApiModel):
    contract_version: Literal["1.1"] = "1.1"
    operation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    query: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=8, ge=1, le=12)
    filters: RetrievalFilters | None = None
    run_context: RunAnalysisContext | None = None
    retrieval_strategy: Literal["fast", "graphrag"] = "fast"
    resume: bool = False

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must not be blank")
        return normalized


class VerifyClaimRequest(ApiModel):
    contract_version: Literal["1.1"] = "1.1"
    operation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    claim: str = Field(min_length=1, max_length=10_000)
    claim_type: ClaimType
    filters: RetrievalFilters | None = None
    run_context: RunAnalysisContext | None = None

    @field_validator("claim")
    @classmethod
    def validate_claim(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("claim must not be blank")
        return normalized


class RagIndexVersions(ApiModel):
    corpus: str | None = None
    graph: str | None = None
    embedding: str | None = None
    reranker: str | None = None
    contract: str = "1.1"
    schema_version: str = "4.0"


class RagCounts(ApiModel):
    sources: int = 0
    passages: int = 0
    assertions: int = 0
    entities: int = 0


class PublicRagStatus(ApiModel):
    contract_version: Literal["1.1"] = "1.1"
    ready: bool
    counts: RagCounts
    index_versions: RagIndexVersions
    qdrant_collection: str
    warnings: list[str] = Field(default_factory=list)


class LiveResponse(ApiModel):
    status: Literal["alive"] = "alive"
    service: Literal["eeg-agent-rag"] = "eeg-agent-rag"
    contract_version: Literal["1.1"] = "1.1"


class ReadyResponse(ApiModel):
    status: Literal["ready", "not_ready"]
    service: Literal["eeg-agent-rag"] = "eeg-agent-rag"
    contract_version: Literal["1.1"] = "1.1"
    warnings: list[str] = Field(default_factory=list)


class RagApiErrorDetail(ApiModel):
    code: str
    message: str
    retryable: bool = False
    operation_id: str | None = None


class RagApiErrorResponse(ApiModel):
    contract_version: Literal["1.1"] = "1.1"
    status: Literal["failed"] = "failed"
    error: RagApiErrorDetail
