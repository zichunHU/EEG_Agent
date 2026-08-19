"""Environment-backed configuration for the EEG literature RAG subsystem."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.models import ErrorCode, RagError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RagSettings(BaseSettings):
    """Validated RAG settings with no embedded credentials or personal paths."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="EEG_AGENT_RAG_",
        extra="ignore",
        case_sensitive=False,
    )

    data_dir: Path = Path(".data/rag")
    sqlite_path: Path | None = None
    operation_dir: Path | None = None
    raw_dir: Path | None = None
    temp_dir: Path | None = None
    cache_dir: Path | None = None
    cache_enabled: bool = True
    checkpoint_enabled: bool = True
    max_source_bytes: int = Field(default=200 * 1024 * 1024, gt=0)

    zotero_library_type: Literal["user", "group"] | None = None
    zotero_library_id: str | None = None
    zotero_api_key: SecretStr | None = None
    zotero_collection_key: str | None = None
    zotero_api_base_url: str = "https://api.zotero.org"
    zotero_page_size: int = Field(default=100, ge=1, le=100)
    zotero_timeout_seconds: float = Field(default=30.0, gt=0)
    zotero_concurrency: int = Field(default=4, ge=1, le=16)
    allow_full_library_sync: bool = False

    mineru_endpoint: str | None = None
    mineru_token: SecretStr | None = None
    mineru_api_mode: Literal["precision_v4", "legacy_multipart"] = "precision_v4"
    mineru_model_version: Literal["pipeline", "vlm"] = "vlm"
    mineru_language: str = "en"
    mineru_enable_table: bool = True
    mineru_enable_formula: bool = True
    mineru_is_ocr: bool = False
    mineru_timeout_seconds: float = Field(default=180.0, gt=0)
    mineru_retries: int = Field(default=3, ge=1, le=10)
    mineru_poll_interval_seconds: float = Field(default=2.0, ge=0.01, le=60.0)
    mineru_poll_timeout_seconds: float = Field(default=1800.0, gt=0)
    mineru_max_result_bytes: int = Field(default=256 * 1024 * 1024, gt=0)

    # Production uses the Qwen OpenAI-compatible Embedding API. Local BGE-M3 is
    # retained as an optional compatibility backend for offline deployments.
    embedding_backend: Literal[
        "qwen_api", "openai_compatible", "bge_m3_local"
    ] = "qwen_api"
    embedding_model_path: str = "BAAI/bge-m3"
    embedding_device: str = "cuda:0"
    embedding_use_fp16: bool = True
    embedding_batch_size: int = Field(default=10, ge=1, le=256)
    embedding_max_length: int = Field(default=8192, ge=128, le=32768)
    embedding_dense_enabled: bool = True
    embedding_sparse_enabled: bool = False
    embedding_endpoint: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-v4"
    embedding_dimension: int = Field(default=1024, ge=64, le=4096)
    embedding_encoding_format: Literal["float"] = "float"
    embedding_api_concurrency: int = Field(default=2, ge=1, le=16)
    embedding_timeout_seconds: float = Field(default=60.0, gt=0)
    embedding_retries: int = Field(default=3, ge=1, le=10)
    local_embedding_fallback_enabled: bool = False
    local_embedding_model: str = "BAAI/bge-m3"
    local_model_device: str = "cpu"

    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "eeg_passages"
    qdrant_timeout_seconds: float = Field(default=30.0, gt=0)
    qdrant_retries: int = Field(default=3, ge=1, le=10)
    qdrant_upsert_batch_size: int = Field(default=128, ge=1, le=1024)

    assertion_extraction_mode: Literal[
        "rule_only", "rule_local_supplement", "local_all"
    ] = "rule_local_supplement"
    assertion_model_backend: Literal[
        "openai_compatible_local", "transformers_local"
    ] = "openai_compatible_local"
    assertion_model_path: str = ""
    assertion_model_endpoint: str | None = None
    assertion_model_device: str = "cuda:0"
    assertion_model_batch_size: int = Field(default=6, ge=1, le=16)
    assertion_model_max_input_chars: int = Field(default=18000, ge=1000, le=100000)
    assertion_model_max_output_tokens: int = Field(default=4096, ge=64, le=32768)
    assertion_model_enable_thinking: bool = False
    extraction_endpoint: str | None = None
    extraction_api_key: SecretStr | None = None
    extraction_model: str = "eeg-evidence-extractor"
    extraction_model_version: str = "3"
    extraction_mode: Literal["rule_only", "hybrid_fast", "full_llm"] = "hybrid_fast"
    extraction_timeout_seconds: float = Field(default=90.0, gt=0)
    extraction_retries: int = Field(default=2, ge=1, le=5)
    extraction_sentence_window: int = Field(default=3, ge=1, le=5)
    extraction_max_assertions_per_passage: int = Field(default=12, ge=1, le=50)
    extraction_workers: int = Field(default=4, ge=1, le=16)
    extraction_batch_size: int = Field(default=6, ge=1, le=16)
    extraction_max_batch_chars: int = Field(default=18000, ge=1000, le=100000)
    extraction_priority_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    extraction_llm_max_passages: int = Field(default=1200, ge=0, le=100000)
    extraction_min_text_chars: int = Field(default=100, ge=0, le=5000)
    extraction_progress_interval_percent: int = Field(default=1, ge=1, le=25)
    extraction_skip_reference_sections: bool = True
    extraction_dynamic_entities_enabled: bool = True
    extraction_definition_relations_enabled: bool = True
    allow_rule_extraction_fallback: bool = True

    reranker_enabled: bool = True
    reranker_backend: Literal[
        "bge_v2_m3_local", "openai_compatible", "disabled"
    ] = "openai_compatible"
    reranker_model_path: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cuda:0"
    reranker_use_fp16: bool = True
    reranker_batch_size: int = Field(default=8, ge=1, le=128)
    reranker_max_length: int = Field(default=8192, ge=128, le=32768)
    reranker_endpoint: str | None = None
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "qwen3-rerank"
    reranker_timeout_seconds: float = Field(default=30.0, gt=0)
    reranker_retries: int = Field(default=2, ge=1, le=5)
    rerank_candidate_limit: int = Field(default=50, ge=1, le=200)
    rerank_selection_pool_size: int = Field(default=20, ge=3, le=50)
    max_passages_per_source: int = Field(default=3, ge=1, le=20)
    min_unique_sources: int = Field(default=1, ge=1, le=20)

    # Generic query-time evidence directness policy. These values change only
    # final in-memory ordering after reranking; they never require rebuilding
    # passages, embeddings, Qdrant, SQLite, assertions, or GraphRAG.
    directness_rerank_enabled: bool = True
    directness_max_adjustment: float = Field(default=0.25, ge=0.0, le=1.0)
    directness_target_title_boost: float = Field(default=0.05, ge=0.0, le=1.0)
    directness_target_abstract_boost: float = Field(default=0.03, ge=0.0, le=1.0)
    directness_query_anchor_boost: float = Field(default=0.08, ge=0.0, le=1.0)
    directness_requested_aspect_boost: float = Field(default=0.14, ge=0.0, le=1.0)
    directness_primary_focus_boost: float = Field(default=0.05, ge=0.0, le=1.0)
    directness_off_target_entity_penalty: float = Field(default=0.16, ge=0.0, le=1.0)
    directness_incidental_mention_penalty: float = Field(default=0.10, ge=0.0, le=1.0)
    directness_unrequested_focus_penalty: float = Field(default=0.24, ge=0.0, le=1.0)
    directness_missing_requested_aspect_penalty: float = Field(default=0.22, ge=0.0, le=1.0)
    directness_focus_escape_anchor_coverage: float = Field(default=0.70, ge=0.0, le=1.0)
    directness_aspect_first_enabled: bool = True

    rule_rerank_min_lexical_coverage: float = Field(default=0.05, ge=0.0, le=1.0)
    model_rerank_min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    local_reranker_fallback_enabled: bool = False
    local_reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Query-time ERP component/family policy. These weights affect only graph
    # scoring and reranking; they do not alter persisted assertions, embeddings,
    # or graph files.
    component_context_constraints_enabled: bool = True
    component_context_match_boost: float = Field(default=1.05, ge=0.0, le=2.0)
    component_context_generic_weight: float = Field(default=0.90, ge=0.0, le=1.0)
    component_context_soft_mismatch_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    component_context_strict_mismatch_weight: float = Field(default=0.15, ge=0.0, le=1.0)

    # Passage construction.
    #
    # Adjacent BODY blocks in the same section may be merged before sentence-aware
    # chunking. Tables, figure captions, method notes, tool references, and section
    # boundaries remain independent.
    passage_target_chars: int = Field(default=3000, ge=200, le=12000)
    passage_overlap_chars: int = Field(default=300, ge=0, le=2000)
    passage_min_chars: int = Field(default=500, ge=1, le=2000)
    passage_merge_small_blocks: bool = True
    passage_merge_max_chars: int = Field(default=6000, ge=200, le=12000)

    dense_candidate_limit: int = Field(default=50, ge=1, le=500)
    bge_sparse_candidate_limit: int = Field(default=50, ge=1, le=500)
    fts_candidate_limit: int = Field(default=40, ge=1, le=500)
    graph_candidate_limit: int = Field(default=12, ge=1, le=500)

    # Low-latency retrieval profile used by retrieval_strategy="fast".  The
    # fast path keeps the core RAG stages (query normalization, dense + FTS
    # recall, RRF fusion, reranking, citations) but deliberately limits query
    # expansion and candidate fan-out before expensive post-processing.
    fast_max_query_variants: int = Field(default=2, ge=1, le=6)
    fast_recall_per_channel_limit: int = Field(default=16, ge=3, le=100)
    fast_candidate_limit: int = Field(default=32, ge=3, le=100)
    # Legacy alias used by older callers/tests for the FTS channel.
    sparse_candidate_limit: int = Field(default=40, ge=1, le=500)
    dense_rrf_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    bge_sparse_rrf_weight: float = Field(default=0.85, ge=0.0, le=5.0)
    fts_rrf_weight: float = Field(default=0.65, ge=0.0, le=5.0)
    graph_rrf_weight: float = Field(default=0.75, ge=0.0, le=5.0)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    graph_max_depth: int = Field(default=1, ge=1, le=2)
    graph_timeout_seconds: float = Field(default=4.0, gt=0.0, le=300.0)
    graph_require_target_role_coverage: bool = True
    graph_skip_when_recall_covers_aspects: bool = True
    graph_max_seeds: int = Field(default=4, ge=1, le=100)
    graph_max_assertions: int = Field(default=18, ge=1, le=500)
    graph_max_paths: int = Field(default=12, ge=1, le=500)
    graph_max_passages: int = Field(default=8, ge=1, le=200)
    graph_gate_candidate_window: int = Field(default=12, ge=1, le=100)
    graph_hybrid_min_candidates: int = Field(default=3, ge=1, le=100)
    graph_hybrid_min_supported_candidates: int = Field(default=2, ge=0, le=100)
    graph_hybrid_min_top_rrf_score: float = Field(default=0.015, ge=0.0, le=10.0)
    graph_warmup_on_startup: bool = True
    graph_result_cache_enabled: bool = True
    graph_result_cache_ttl_seconds: float = Field(default=900.0, gt=0.0, le=86400.0)
    graph_result_cache_max_entries: int = Field(default=256, ge=1, le=4096)
    graph_skip_simple_single_entity_queries: bool = True
    max_top_k: int = Field(default=20, ge=1, le=100)
    allow_sparse_fallback: bool = True
    allow_dense_fallback: bool = True
    domain_gate_enabled: bool = True
    route_document_filter_enabled: bool = True

    # LlamaIndex GraphRAG orchestration. The existing SQLite/Qdrant stores remain
    # authoritative; LlamaIndex persists a versioned property-graph projection.
    llamaindex_enabled: bool = True
    llamaindex_required: bool = False
    llamaindex_shadow_mode: bool = False
    llamaindex_graph_dir: Path | None = None
    llamaindex_graph_schema_version: str = "4.0"
    llamaindex_workflow_timeout_seconds: float = Field(default=300.0, gt=0)
    llamaindex_graph_rrf_weight: float = Field(default=0.35, ge=0.0, le=2.0)
    llamaindex_assertion_min_confidence: float = Field(default=0.40, ge=0.0, le=1.0)
    llamaindex_binding_min_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    llamaindex_max_assertions_per_entity: int = Field(default=20, ge=1, le=500)
    llamaindex_max_assertions_per_predicate: int = Field(default=10, ge=1, le=500)
    llamaindex_max_assertions_per_source: int = Field(default=3, ge=1, le=100)
    llamaindex_graph_only_candidate_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    llamaindex_cleanup_keep_versions: int = Field(default=2, ge=1, le=20)
    llamaindex_query_engine_enabled: bool = True
    llamaindex_response_synthesis_enabled: bool = True
    llamaindex_response_mode: Literal["compact", "refine", "tree_summarize"] = "compact"
    llamaindex_answer_context_window: int = Field(default=32768, ge=2048, le=262144)
    llamaindex_answer_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llamaindex_answer_max_context_chars: int = Field(default=30000, ge=1000, le=200000)
    llamaindex_require_citations: bool = True
    llamaindex_min_citation_coverage: float = Field(default=0.80, ge=0.0, le=1.0)
    llamaindex_native_ingestion_enabled: bool = True
    llamaindex_multi_query_enabled: bool = True
    llamaindex_max_query_variants: int = Field(default=6, ge=1, le=12)
    llamaindex_query_fusion_num_queries: int = Field(default=6, ge=1, le=12)
    llamaindex_aspect_coverage_enabled: bool = True
    llamaindex_min_aspect_coverage: float = Field(default=0.50, ge=0.0, le=1.0)
    llamaindex_aspect_coverage_min_score_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    llamaindex_result_context_weight: float = Field(default=1.0, ge=0.0, le=2.0)
    llamaindex_background_context_weight: float = Field(default=0.85, ge=0.0, le=2.0)
    llamaindex_method_context_weight: float = Field(default=0.65, ge=0.0, le=2.0)
    llamaindex_hypothesis_context_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    evidence_section_results_weight: float = Field(default=1.0, ge=0.0, le=2.0)
    evidence_section_discussion_weight: float = Field(default=0.98, ge=0.0, le=2.0)
    evidence_section_background_weight: float = Field(default=0.70, ge=0.0, le=2.0)
    evidence_section_methods_weight: float = Field(default=0.45, ge=0.0, le=2.0)


    # Stages are checkpointed independently. Non-dependent stages continue after
    # a failure, but activation occurs only when every required gate passes.
    build_cleanup_stale_versions: bool = True
    build_keep_successful_operation_dirs: int = Field(default=10, ge=1, le=1000)

    log_level: str = "INFO"

    @field_validator("qdrant_collection")
    @classmethod
    def enforce_single_collection(cls, value: str) -> str:
        if value != "eeg_passages":
            raise ValueError("the only supported production collection is eeg_passages")
        return value

    @field_validator(
        "zotero_api_base_url",
        "mineru_endpoint",
        "embedding_endpoint",
        "qdrant_url",
        "extraction_endpoint",
        "assertion_model_endpoint",
        "reranker_endpoint",
    )
    @classmethod
    def strip_urls(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_chunking(self) -> Self:
        if self.passage_overlap_chars >= self.passage_target_chars:
            raise ValueError(
                "passage_overlap_chars must be smaller than passage_target_chars"
            )
        if self.passage_min_chars > self.passage_target_chars:
            raise ValueError(
                "passage_min_chars must not exceed passage_target_chars"
            )
        if self.passage_merge_max_chars < self.passage_min_chars:
            raise ValueError(
                "passage_merge_max_chars must be at least passage_min_chars"
            )
        if self.mineru_poll_interval_seconds >= self.mineru_poll_timeout_seconds:
            raise ValueError(
                "mineru_poll_interval_seconds must be smaller than "
                "mineru_poll_timeout_seconds"
            )
        # Explicit endpoints on old deployments remain authoritative.
        if self.embedding_endpoint and self.embedding_backend == "bge_m3_local":
            self.embedding_backend = "openai_compatible"
        if self.embedding_backend in {"qwen_api", "openai_compatible"}:
            # The selected architecture is Qwen Dense + SQLite FTS + GraphRAG.
            # Learned sparse vectors are only available from the local BGE backend.
            self.embedding_sparse_enabled = False
        if self.reranker_endpoint and self.reranker_backend == "bge_v2_m3_local":
            self.reranker_backend = "openai_compatible"
        if (
            self.embedding_endpoint
            and self.embedding_model == "text-embedding-v4"
            and "/compatible-api/" in self.embedding_endpoint
        ):
            raise ValueError(
                "text-embedding-v4 uses /compatible-mode/v1/embeddings, not "
                "/compatible-api/v1/embeddings"
            )
        if (
            self.reranker_endpoint
            and self.reranker_model == "qwen3-rerank"
            and "/compatible-mode/" in self.reranker_endpoint
        ):
            raise ValueError(
                "qwen3-rerank uses /compatible-api/v1/reranks, not "
                "/compatible-mode/v1/reranks"
            )
        if self.assertion_model_endpoint is None and self.extraction_endpoint:
            self.assertion_model_endpoint = self.extraction_endpoint
        if self.extraction_endpoint is None and self.assertion_model_endpoint:
            self.extraction_endpoint = self.assertion_model_endpoint
        mode_map = {
            "rule_only": "rule_only",
            "rule_local_supplement": "hybrid_fast",
            "local_all": "full_llm",
        }
        reverse_mode_map = {
            "rule_only": "rule_only",
            "hybrid_fast": "rule_local_supplement",
            "full_llm": "local_all",
        }
        # Do not overwrite an explicitly supplied legacy setting. This keeps old
        # deployment files and tests source-compatible while making the new name
        # authoritative for newly written configuration.
        if (
            "assertion_extraction_mode" in self.model_fields_set
            and "extraction_mode" in self.model_fields_set
        ):
            mapped_mode = mode_map[self.assertion_extraction_mode]
            if self.extraction_mode != mapped_mode:
                # ``.env`` commonly contains the new field while tests and older
                # callers pass the legacy field explicitly. When the two disagree,
                # preserve the directly supplied legacy value and synchronize the
                # new name. Consistent values remain unchanged.
                self.assertion_extraction_mode = reverse_mode_map[self.extraction_mode]
            else:
                self.extraction_mode = mapped_mode
        elif "assertion_extraction_mode" in self.model_fields_set:
            self.extraction_mode = mode_map[self.assertion_extraction_mode]
        elif "extraction_mode" in self.model_fields_set:
            self.assertion_extraction_mode = reverse_mode_map[self.extraction_mode]
        else:
            self.extraction_mode = mode_map[self.assertion_extraction_mode]
        if "assertion_model_batch_size" in self.model_fields_set:
            self.extraction_batch_size = self.assertion_model_batch_size
        elif "extraction_batch_size" in self.model_fields_set:
            self.assertion_model_batch_size = self.extraction_batch_size
        if "assertion_model_max_input_chars" in self.model_fields_set:
            self.extraction_max_batch_chars = self.assertion_model_max_input_chars
        elif "extraction_max_batch_chars" in self.model_fields_set:
            self.assertion_model_max_input_chars = self.extraction_max_batch_chars
        if self.embedding_model_path == "BAAI/bge-m3" and self.local_embedding_model != "BAAI/bge-m3":
            self.embedding_model_path = self.local_embedding_model
        if self.embedding_device == "cuda:0" and self.local_model_device != "cpu":
            self.embedding_device = self.local_model_device
        if self.reranker_model_path == "BAAI/bge-reranker-v2-m3" and self.local_reranker_model != "BAAI/bge-reranker-v2-m3":
            self.reranker_model_path = self.local_reranker_model
        return self

    @property
    def assertion_model_configured(self) -> bool:
        """Return whether the selected local supplementation backend is usable."""

        if self.assertion_model_backend == "transformers_local":
            return bool(self.assertion_model_path)
        return bool(self.assertion_model_endpoint or self.extraction_endpoint)

    @property
    def resolved_sqlite_path(self) -> Path:
        return self.sqlite_path or self.data_dir / "rag.db"

    @property
    def resolved_operation_dir(self) -> Path:
        return self.operation_dir or self.data_dir / "operations"

    @property
    def resolved_raw_dir(self) -> Path:
        return self.raw_dir or self.data_dir / "raw"

    @property
    def resolved_temp_dir(self) -> Path:
        return self.temp_dir or self.data_dir / "tmp"

    @property
    def resolved_cache_dir(self) -> Path:
        return self.cache_dir or self.data_dir / "cache"

    @property
    def resolved_llamaindex_graph_dir(self) -> Path:
        return self.llamaindex_graph_dir or self.data_dir / "llamaindex_graph"

    def ensure_directories(self) -> None:
        """Create runtime directories only; source directories are never mutated here."""

        for path in (
            self.data_dir,
            self.resolved_operation_dir,
            self.resolved_raw_dir,
            self.resolved_temp_dir,
            self.resolved_cache_dir,
            self.resolved_llamaindex_graph_dir,
            self.resolved_sqlite_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def require_zotero(self, collection_key: str | None) -> None:
        if not self.zotero_library_type or not self.zotero_library_id or not self.zotero_api_key:
            raise RagError(ErrorCode.ZOTERO_CONFIG_MISSING, "Zotero configuration is incomplete")
        selected = collection_key or self.zotero_collection_key
        if not selected and not self.allow_full_library_sync:
            raise RagError(
                ErrorCode.ZOTERO_CONFIG_MISSING,
                "collection_key is required unless full-library sync is explicitly enabled",
            )

    def redacted_summary(self) -> dict[str, object]:
        """Return a safe configuration summary for operation documents."""

        return {
            "data_dir": str(self.data_dir),
            "sqlite_path": str(self.resolved_sqlite_path),
            "cache_dir": str(self.resolved_cache_dir),
            "cache_enabled": self.cache_enabled,
            "checkpoint_enabled": self.checkpoint_enabled,
            "qdrant_url_configured": bool(self.qdrant_url),
            "qdrant_collection": self.qdrant_collection,
            "qdrant_retries": self.qdrant_retries,
            "qdrant_upsert_batch_size": self.qdrant_upsert_batch_size,
            "mineru_configured": bool(self.mineru_endpoint),
            "mineru_api_mode": self.mineru_api_mode,
            "mineru_model_version": self.mineru_model_version,
            "mineru_poll_timeout_seconds": self.mineru_poll_timeout_seconds,
            "embedding_backend": self.embedding_backend,
            "embedding_model": (
                self.embedding_model
                if self.embedding_backend in {"qwen_api", "openai_compatible"}
                else self.embedding_model_path
            ),
            "embedding_dimension": self.embedding_dimension,
            "embedding_configured": bool(self.embedding_endpoint)
            or self.embedding_backend == "bge_m3_local",
            "embedding_sparse_enabled": self.embedding_sparse_enabled,
            "local_embedding_fallback_enabled": self.local_embedding_fallback_enabled,
            "local_embedding_model": self.local_embedding_model,
            "assertion_extraction_mode": self.assertion_extraction_mode,
            "extraction_mode": self.extraction_mode,
            "extraction_model": self.extraction_model,
            "extraction_configured": self.assertion_model_configured,
            "extraction_workers": self.extraction_workers,
            "extraction_batch_size": self.extraction_batch_size,
            "extraction_priority_threshold": self.extraction_priority_threshold,
            "extraction_llm_max_passages": self.extraction_llm_max_passages,
            "reranker_backend": self.reranker_backend,
            "reranker_model": (
                self.reranker_model
                if self.reranker_backend == "openai_compatible"
                else self.reranker_model_path
            ),
            "reranker_configured": bool(self.reranker_endpoint)
            or self.reranker_backend == "bge_v2_m3_local",
            "local_reranker_fallback_enabled": self.local_reranker_fallback_enabled,
            "local_reranker_model": self.local_reranker_model,
            "rerank_selection_pool_size": self.rerank_selection_pool_size,
            "fast_max_query_variants": self.fast_max_query_variants,
            "fast_recall_per_channel_limit": self.fast_recall_per_channel_limit,
            "fast_candidate_limit": self.fast_candidate_limit,
            "max_passages_per_source": self.max_passages_per_source,
            "min_unique_sources": self.min_unique_sources,
            "directness_rerank_enabled": self.directness_rerank_enabled,
            "directness_max_adjustment": self.directness_max_adjustment,
            "directness_aspect_first_enabled": self.directness_aspect_first_enabled,
            "passage_target_chars": self.passage_target_chars,
            "passage_overlap_chars": self.passage_overlap_chars,
            "passage_min_chars": self.passage_min_chars,
            "passage_merge_small_blocks": self.passage_merge_small_blocks,
            "passage_merge_max_chars": self.passage_merge_max_chars,
            "llamaindex_enabled": self.llamaindex_enabled,
            "llamaindex_required": self.llamaindex_required,
            "llamaindex_shadow_mode": self.llamaindex_shadow_mode,
            "llamaindex_graph_schema_version": self.llamaindex_graph_schema_version,
            "llamaindex_graph_rrf_weight": self.llamaindex_graph_rrf_weight,
            "llamaindex_workflow_timeout_seconds": self.llamaindex_workflow_timeout_seconds,
            "graph_timeout_seconds": self.graph_timeout_seconds,
            "graph_max_seeds": self.graph_max_seeds,
            "graph_max_assertions": self.graph_max_assertions,
            "graph_max_paths": self.graph_max_paths,
            "graph_max_passages": self.graph_max_passages,
            "graph_gate_candidate_window": self.graph_gate_candidate_window,
            "graph_hybrid_min_candidates": self.graph_hybrid_min_candidates,
            "graph_hybrid_min_supported_candidates": (
                self.graph_hybrid_min_supported_candidates
            ),
            "graph_hybrid_min_top_rrf_score": self.graph_hybrid_min_top_rrf_score,
            "graph_warmup_on_startup": self.graph_warmup_on_startup,
            "graph_result_cache_enabled": self.graph_result_cache_enabled,
            "graph_result_cache_ttl_seconds": self.graph_result_cache_ttl_seconds,
            "graph_result_cache_max_entries": self.graph_result_cache_max_entries,
            "llamaindex_query_engine_enabled": self.llamaindex_query_engine_enabled,
            "llamaindex_response_synthesis_enabled": self.llamaindex_response_synthesis_enabled,
            "llamaindex_response_mode": self.llamaindex_response_mode,
            "llamaindex_require_citations": self.llamaindex_require_citations,
            "zotero_configured": bool(
                self.zotero_library_type and self.zotero_library_id and self.zotero_api_key
            ),
        }


@lru_cache
def get_rag_settings() -> RagSettings:
    """Return cached environment settings for command-line and service use."""

    settings = RagSettings()
    settings.ensure_directories()
    return settings
