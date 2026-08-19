"""Validated contracts shared by the EEG literature RAG subsystem."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONTRACT_VERSION = "1.1"
SCHEMA_VERSION = "4.0"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(UTC)


class RagModel(BaseModel):
    """Strict base model for public and cross-module RAG data."""

    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class DocumentType(StrEnum):
    PAPER = "paper"
    TOOL_DOCUMENTATION = "tool_documentation"
    TEXTBOOK = "textbook"
    COURSE_MATERIAL = "course_material"


class ImportMode(StrEnum):
    ZOTERO_PDF = "zotero_pdf"
    LOCAL_PDF = "local_pdf"
    MARKDOWN = "markdown"


class PassageType(StrEnum):
    BODY = "body"
    TABLE = "table"
    FIGURE_CAPTION = "figure_caption"
    METHOD_NOTE = "method_note"
    TOOL_REFERENCE = "tool_reference"


class EntityType(StrEnum):
    ERP_COMPONENT = "ERPComponent"
    FREQUENCY_BAND = "FrequencyBand"
    BRAIN_REGION = "BrainRegion"
    ELECTRODE_OR_ROI = "ElectrodeOrROI"
    TIME_WINDOW = "TimeWindow"
    PARADIGM = "Paradigm"
    CONDITION = "Condition"
    COGNITIVE_PROCESS = "CognitiveProcess"
    MEASUREMENT = "Measurement"
    STATISTICAL_METHOD = "StatisticalMethod"
    TOOL_FUNCTION = "ToolFunction"
    POPULATION = "Population"
    PROCEDURE = "Procedure"
    PROCEDURE_STEP = "ProcedureStep"
    PARAMETER_SETTING = "ParameterSetting"
    SIGNAL_FEATURE = "SignalFeature"


class AssertionRole(StrEnum):
    SUBJECT = "subject"
    OBJECT = "object"
    PARADIGM = "paradigm"
    CONDITION = "condition"
    ERP_COMPONENT_OR_BAND = "erp_component_or_band"
    MEASUREMENT = "measurement"
    TIME_WINDOW = "time_window"
    ELECTRODE_OR_ROI = "electrode_or_roi"
    POPULATION = "population"
    STATISTICAL_METHOD = "statistical_method"
    COGNITIVE_PROCESS = "cognitive_process"
    TOOL_FUNCTION = "tool_function"
    OPERATION = "operation"
    PARAMETER = "parameter"
    BRAIN_REGION = "brain_region"
    PROCEDURE = "procedure"
    PROCEDURE_STEP = "procedure_step"
    PARAMETER_SETTING = "parameter_setting"
    SIGNAL_FEATURE = "signal_feature"
    SUPPORTING_ENTITY = "supporting_entity"


class ValidationStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    REVIEW = "review"


class QueryRoute(StrEnum):
    TOOL_DOCUMENTATION = "tool_documentation"
    SCIENTIFIC_EVIDENCE = "scientific_evidence"
    OUT_OF_DOMAIN = "out_of_domain"




class ComponentContext(StrEnum):
    """Query-time ERP component/family context used for retrieval constraints."""

    # P300/P3 family. The subtype values are kept for backward compatibility.
    GENERIC_P300 = "generic_p300"
    TARGET_P3B = "target_p3b"
    NOGO_P3 = "nogo_p3"
    NOVELTY_P3A = "novelty_p3a"

    # Other ERP components currently recognized by the EEG alias registry.
    P100 = "p100"
    N100 = "n100"
    N200 = "n200"
    N2PC = "n2pc"
    N400 = "n400"
    P600 = "p600"
    MMN = "mmn"
    ERN = "ern"
    LRP = "lrp"
    CNV = "cnv"
    FRN = "frn"
    REWP = "rewp"
    LPP = "lpp"

    UNKNOWN = "unknown"


class QueryAspect(StrEnum):
    """EEG-specific answer dimensions used for query decomposition and coverage."""

    COMPONENT = "component"
    TIME_WINDOW = "time_window"
    TOPOGRAPHY = "topography"
    PARADIGM = "paradigm"
    CONDITION = "condition"
    MEASUREMENT = "measurement"
    COGNITIVE_INTERPRETATION = "cognitive_interpretation"
    PROCEDURE = "procedure"
    PARAMETER = "parameter"
    DATA_QUALITY = "data_quality"
    DIRECT_SUPPORT = "direct_support"
    SINGLE_SUBJECT_LIMITATION = "single_subject_limitation"
    ALTERNATIVE_EXPLANATION = "alternative_explanation"


class QueryVariant(RagModel):
    """One deterministic multilingual retrieval query and its intended aspect."""

    text: str = Field(min_length=1)
    aspect: QueryAspect | None = None
    weight: float = Field(default=1.0, gt=0.0, le=3.0)
    source: Literal["original", "canonical", "aspect", "run_context"] = "original"


class EvidenceRole(StrEnum):
    """How a retrieved passage should be used in a scientific answer."""

    SUPPORT = "support"
    LIMITATION = "limitation"
    CONTRADICTION = "contradiction"
    BACKGROUND = "background"


class ClaimType(StrEnum):
    OBSERVED = "OBSERVED"
    LITERATURE = "LITERATURE"
    INTERPRETATION = "INTERPRETATION"


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class OperationStatus(StrEnum):
    STARTED = "started"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class ErrorCode(StrEnum):
    CONFIG_MISSING = "RAG_CONFIG_MISSING"
    DEPENDENCY_MISSING = "RAG_DEPENDENCY_MISSING"
    SOURCE_NOT_FOUND = "RAG_SOURCE_NOT_FOUND"
    SOURCE_UNSUPPORTED = "RAG_SOURCE_UNSUPPORTED"
    ZOTERO_CONFIG_MISSING = "RAG_ZOTERO_CONFIG_MISSING"
    ZOTERO_AUTH_FAILED = "RAG_ZOTERO_AUTH_FAILED"
    ZOTERO_SYNC_FAILED = "RAG_ZOTERO_SYNC_FAILED"
    ZOTERO_ITEM_UNAVAILABLE = "RAG_ZOTERO_ITEM_UNAVAILABLE"
    ZOTERO_PDF_NOT_FOUND = "RAG_ZOTERO_PDF_NOT_FOUND"
    ZOTERO_DOWNLOAD_FAILED = "RAG_ZOTERO_DOWNLOAD_FAILED"
    ZOTERO_ATTACHMENT_INVALID = "RAG_ZOTERO_ATTACHMENT_INVALID"
    PARSE_FAILED = "RAG_PARSE_FAILED"
    CLEAN_FAILED = "RAG_CLEAN_FAILED"
    PASSAGE_INVALID = "RAG_PASSAGE_INVALID"
    EMBEDDING_UNAVAILABLE = "RAG_EMBEDDING_UNAVAILABLE"
    EMBEDDING_DIMENSION_MISMATCH = "RAG_EMBEDDING_DIMENSION_MISMATCH"
    QDRANT_UNAVAILABLE = "RAG_QDRANT_UNAVAILABLE"
    FTS_UNAVAILABLE = "RAG_FTS_UNAVAILABLE"
    INDEX_NOT_READY = "RAG_INDEX_NOT_READY"
    EXTRACTION_FAILED = "RAG_EXTRACTION_FAILED"
    ASSERTION_INVALID = "RAG_ASSERTION_INVALID"
    GRAPH_LIMIT_REACHED = "RAG_GRAPH_LIMIT_REACHED"
    GRAPH_TIMEOUT = "RAG_GRAPH_TIMEOUT"
    MISSING_ASPECT = "RAG_MISSING_ASPECT"
    WEAK_ASPECT = "RAG_WEAK_ASPECT"
    MISSING_TARGET_ALIGNED_ASPECT = "RAG_MISSING_TARGET_ALIGNED_ASPECT"
    NO_DIRECT_UI_HCI_EVIDENCE = "RAG_NO_DIRECT_UI_HCI_EVIDENCE"
    TOP_K_BELOW_ASPECT_COUNT = "RAG_TOP_K_BELOW_ASPECT_COUNT"
    LLAMAINDEX_UNAVAILABLE = "RAG_LLAMA_INDEX_UNAVAILABLE"
    LLAMAINDEX_WORKFLOW_FAILED = "RAG_LLAMA_INDEX_WORKFLOW_FAILED"
    LLAMAINDEX_GRAPH_FAILED = "RAG_LLAMA_INDEX_GRAPH_FAILED"
    LLAMAINDEX_QUERY_ENGINE_FAILED = "RAG_LLAMA_INDEX_QUERY_ENGINE_FAILED"
    GRAPH_SCHEMA_INVALID = "RAG_GRAPH_SCHEMA_INVALID"
    RERANK_DEGRADED = "RAG_RERANK_DEGRADED"
    NO_EVIDENCE = "RAG_NO_EVIDENCE"
    OUT_OF_DOMAIN = "RAG_OUT_OF_DOMAIN"
    LOW_RELEVANCE = "RAG_LOW_RELEVANCE"
    ROUTE_FILTER_FALLBACK = "RAG_ROUTE_FILTER_FALLBACK"
    CITATION_INCOMPLETE = "RAG_CITATION_INCOMPLETE"
    CONTEXT_INVALID = "RAG_CONTEXT_INVALID"
    BUILD_GATE_FAILED = "RAG_BUILD_GATE_FAILED"
    BUILD_PARTIAL = "RAG_BUILD_PARTIAL"
    BUILD_STAGE_FAILED = "RAG_BUILD_STAGE_FAILED"
    CHECKPOINT_NOT_FOUND = "RAG_CHECKPOINT_NOT_FOUND"
    CHECKPOINT_INVALID = "RAG_CHECKPOINT_INVALID"
    CHECKPOINT_INPUT_CHANGED = "RAG_CHECKPOINT_INPUT_CHANGED"


class RagError(RuntimeError):
    """Internal exception carrying a stable public error code."""

    def __init__(self, code: ErrorCode | str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = message
        self.retryable = retryable


class SparseEmbedding(RagModel):
    """Portable learned-sparse vector representation used by Qdrant."""

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sparse_vector(self) -> Self:
        if len(self.indices) != len(self.values):
            raise ValueError("sparse embedding indices/values length mismatch")
        if any(index < 0 for index in self.indices):
            raise ValueError("sparse embedding indices must be non-negative")
        return self


class EmbeddingBatch(RagModel):
    """Dense embeddings plus optional learned-sparse vectors."""

    dense_vectors: list[list[float]] = Field(default_factory=list)
    sparse_vectors: list[SparseEmbedding] = Field(default_factory=list)
    model_version: str
    dimension: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_batch(self) -> Self:
        if (
            self.dense_vectors
            and self.sparse_vectors
            and len(self.dense_vectors) != len(self.sparse_vectors)
        ):
            raise ValueError("dense/sparse embedding count mismatch")
        if self.dense_vectors:
            dimensions = {len(vector) for vector in self.dense_vectors}
            if dimensions != {self.dimension}:
                raise ValueError("dense embedding dimensions are inconsistent")
        return self


class QueryEmbedding(RagModel):
    """One query embedding for dense and learned-sparse retrieval."""

    dense_vector: list[float] = Field(default_factory=list)
    sparse_vector: SparseEmbedding = Field(default_factory=SparseEmbedding)
    model_version: str
    dimension: int = Field(ge=0)


class SourceDocument(RagModel):
    source_id: str
    title: str = Field(min_length=1)
    document_type: DocumentType
    source_path: str
    import_mode: ImportMode
    original_filename: str
    zotero_library_type: str | None = None
    zotero_library_id: str | None = None
    zotero_item_key: str | None = None
    zotero_attachment_key: str | None = None
    zotero_collection_key: str | None = None
    content_hash: str
    doi: str | None = None
    canonical_url: str | None = None
    version: str
    language: str = "unknown"
    parser_name: str
    parser_version: str
    active: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedBlock(RagModel):
    """A cleaned semantic block before passage chunking."""

    section_path: list[str] = Field(default_factory=list)
    section_title: str | None = None
    passage_type: PassageType = PassageType.BODY
    text: str
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.char_end < self.char_start:
            raise ValueError("char_end must be greater than or equal to char_start")
        return self


class ParsedDocument(RagModel):
    title: str
    normalized_text: str
    blocks: list[ParsedBlock]
    language: str = "unknown"
    parser_name: str
    parser_version: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Passage(RagModel):
    passage_id: str
    source_id: str
    parent_passage_id: str | None = None
    section_path: list[str] = Field(default_factory=list)
    section_title: str | None = None
    passage_type: PassageType
    text: str = Field(min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    token_count: int = Field(ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str
    corpus_version: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class EntityMention(RagModel):
    passage_id: str
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class Entity(RagModel):
    entity_id: str
    entity_type: EntityType
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    source_mentions: list[EntityMention] = Field(default_factory=list)
    normalization_confidence: float = Field(ge=0, le=1)


class AssertionBinding(RagModel):
    assertion_id: str
    entity_id: str
    role: AssertionRole
    mention_text: str | None = None
    mention_start: int | None = Field(default=None, ge=0)
    mention_end: int | None = Field(default=None, ge=0)
    binding_confidence: float = Field(default=1.0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_mention_range(self) -> Self:
        if self.mention_start is not None and self.mention_end is not None:
            if self.mention_end <= self.mention_start:
                raise ValueError("mention_end must be greater than mention_start")
        return self


class EvidenceAssertion(RagModel):
    assertion_id: str
    source_id: str
    passage_id: str
    subject: str
    predicate: str
    object: str
    evidence_text: str
    evidence_char_start: int = Field(ge=0)
    evidence_char_end: int = Field(ge=0)
    paradigm: str | None = None
    condition_comparison: str | None = None
    erp_component_or_band: str | None = None
    measurement: str | None = None
    time_window: str | None = None
    electrode_or_roi: str | None = None
    direction: str | None = None
    population: str | None = None
    statistical_context: str | None = None
    limitations: str | None = None
    claim_context: Literal[
        "result",
        "background",
        "method",
        "recommendation",
        "limitation",
        "hypothesis",
    ] = "result"
    study_design: str | None = None
    modality: Literal["ERP", "EEG", "TFR", "connectivity", "tool", "mixed"] | None = None
    polarity_convention: str | None = None
    evidence_type: str = "literature"
    extraction_model: str
    extraction_model_version: str
    extraction_method: Literal["rule", "local_model"] = "rule"
    extraction_backend: str = "multi-sentence-rule-extractor"
    rule_version: str | None = None
    prompt_version: str | None = None
    supplement_reason: str | None = None
    negated: bool = False
    hedged: bool = False
    extraction_confidence: float = Field(ge=0, le=1)
    validation_status: ValidationStatus
    validation_warnings: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    bindings: list[AssertionBinding] = Field(default_factory=list)
    graph_version: str | None = None

    @model_validator(mode="after")
    def validate_evidence_range(self) -> Self:
        if self.evidence_char_end <= self.evidence_char_start:
            raise ValueError("evidence_char_end must be greater than evidence_char_start")
        return self


class RunAnalysisContext(RagModel):
    run_id: str
    paradigm: str | None = None
    paradigm_aliases: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    condition_aliases: dict[str, list[str]] = Field(default_factory=dict)
    focus_conditions: list[str] = Field(default_factory=list)
    focus_components: list[str] = Field(default_factory=list)
    focus_frequency_bands: list[str] = Field(default_factory=list)
    erp_results: dict[str, Any] = Field(default_factory=dict)
    tfr_results: dict[str, Any] = Field(default_factory=dict)
    statistics: dict[str, Any] = Field(default_factory=dict)
    electrodes_or_rois: list[str] = Field(default_factory=list)
    time_windows: list[str] = Field(default_factory=list)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    behavioral_results: dict[str, Any] = Field(default_factory=dict)
    data_quality: dict[str, Any] = Field(default_factory=dict)
    source_artifact_ids: list[str] = Field(default_factory=list)


class RetrievalFilters(RagModel):
    """Whitelisted filters; arbitrary SQL and Qdrant expressions are never accepted."""

    document_types: list[DocumentType] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    section_titles: list[str] = Field(default_factory=list)


class QueryGraphPlan(RagModel):
    route: QueryRoute
    seed_entity_ids: list[str] = Field(default_factory=list)
    requested_entity_types: list[EntityType] = Field(default_factory=list)
    allowed_predicates: list[str] = Field(default_factory=list)
    allowed_roles: list[AssertionRole] = Field(default_factory=list)
    paradigm: str | None = None
    conditions: list[str] = Field(default_factory=list)
    measurement: str | None = None
    time_window: str | None = None
    electrode_or_roi: str | None = None
    population: str | None = None
    max_depth: int = Field(default=1, ge=1, le=3)
    query_variants: list[QueryVariant] = Field(default_factory=list)
    requested_aspects: list[QueryAspect] = Field(default_factory=list)
    component_names: list[str] = Field(default_factory=list)
    frequency_bands: list[str] = Field(default_factory=list)
    preferred_component_context: ComponentContext | None = None
    compatible_component_contexts: list[ComponentContext] = Field(default_factory=list)
    disfavored_component_contexts: list[ComponentContext] = Field(default_factory=list)
    strict_component_context: bool = False
    requires_relation_reasoning: bool = False
    relation_signals: list[str] = Field(default_factory=list)
    planner_version: str = "llamaindex-eeg-plan-v7"


class GraphGateDecision(RagModel):
    """Auditable decision made after hybrid recall and before graph expansion."""

    should_run: bool = False
    reasons: list[str] = Field(default_factory=list)
    relation_query: bool = False
    low_relevance: bool = False
    hybrid_evidence_insufficient: bool = False
    simple_fast_path: bool = False
    missing_critical_aspects: list[str] = Field(default_factory=list)
    covered_aspects: list[str] = Field(default_factory=list)
    top_rrf_score: float = 0.0
    candidate_count: int = 0
    supported_candidate_count: int = 0
    multi_channel_candidate_count: int = 0


class SearchCandidate(RagModel):
    passage_id: str
    source_id: str
    text: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    retrieval_sources: list[str] = Field(default_factory=list)
    dense_rank: int | None = None
    bge_sparse_rank: int | None = None
    fts_rank: int | None = None
    graph_rank: int | None = None
    dense_score: float | None = None
    bge_sparse_score: float | None = None
    fts_score: float | None = None
    # Backward-compatible aliases for callers that still label SQLite FTS as sparse.
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    graph_score: float = 0.0
    matched_terms: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphFrameworkInfo(RagModel):
    framework: str = "llamaindex"
    framework_version: str | None = None
    graph_schema_version: str = "2.0"
    property_graph_backend: str = "simple_property_graph"
    shadow_mode: bool = False


class RetrievalOutcome(RagModel):
    normalized_query: str
    route: QueryRoute
    candidates: list[SearchCandidate] = Field(default_factory=list)
    entity_matches: list[EntityMatch] = Field(default_factory=list)
    graph_paths: list[GraphPath] = Field(default_factory=list)
    query_plan: QueryGraphPlan | None = None
    framework_info: GraphFrameworkInfo | None = None
    shadow_metrics: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    query_variants: list[QueryVariant] = Field(default_factory=list)
    requested_aspects: list[QueryAspect] = Field(default_factory=list)
    aspect_coverage: dict[str, float] = Field(default_factory=dict)
    graph_gate: GraphGateDecision = Field(default_factory=GraphGateDecision)


class PassageEvidence(RagModel):
    passage_id: str
    source_id: str
    text: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    retrieval_sources: list[str]
    dense_score: float | None = None
    bge_sparse_score: float | None = None
    fts_score: float | None = None
    sparse_score: float | None = None
    fusion_score: float
    rerank_score: float | None = None
    source_location: str
    evidence_role: EvidenceRole = EvidenceRole.BACKGROUND
    aspect_hits: list[QueryAspect] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityMatch(RagModel):
    entity_id: str
    entity_type: EntityType
    canonical_name: str
    matched_text: str
    source: str
    confidence: float = Field(ge=0, le=1)


class GraphPath(RagModel):
    entity_id: str
    assertion_id: str
    passage_id: str
    depth: int = Field(ge=1, le=3)
    role: AssertionRole | None = None
    predicate: str | None = None
    related_entity_ids: list[str] = Field(default_factory=list)
    assertion_confidence: float | None = Field(default=None, ge=0, le=1)
    context_match_score: float = Field(default=0.0, ge=0, le=1)
    path_score: float = Field(default=0.0, ge=0)
    explanation: str | None = None


class Citation(RagModel):
    citation_id: str
    source_id: str
    passage_id: str
    title: str
    locator: str
    doi: str | None = None
    canonical_url: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_title: str | None = None
    complete: bool = True
    warnings: list[str] = Field(default_factory=list)


class ConditionMatch(RagModel):
    overall: str = "not_assessed"
    paradigm: str = "not_assessed"
    conditions: str = "not_assessed"
    time_window: str = "not_assessed"
    electrode_or_roi: str = "not_assessed"
    measurement: str = "not_assessed"
    population: str = "not_assessed"
    details: list[str] = Field(default_factory=list)


class EvidenceBundle(RagModel):
    contract_version: str = CONTRACT_VERSION
    status: Literal["ready", "partial", "not_ready"] = "ready"
    operation_id: str
    query: str
    normalized_query: str
    route: QueryRoute
    passages: list[PassageEvidence] = Field(default_factory=list)
    assertions: list[EvidenceAssertion] = Field(default_factory=list)
    entity_matches: list[EntityMatch] = Field(default_factory=list)
    graph_paths: list[GraphPath] = Field(default_factory=list)
    query_plan: QueryGraphPlan | None = None
    framework_info: GraphFrameworkInfo | None = None
    shadow_metrics: dict[str, float] = Field(default_factory=dict)
    citations: list[Citation] = Field(default_factory=list)
    condition_match: ConditionMatch = Field(default_factory=ConditionMatch)
    warnings: list[str] = Field(default_factory=list)
    corpus_version: str | None = None
    graph_version: str | None = None
    embedding_version: str | None = None
    reranker_version: str | None = None
    index_versions: dict[str, str] = Field(default_factory=dict)
    retrieval_trace: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    degraded_components: list[str] = Field(default_factory=list)
    query_variants: list[QueryVariant] = Field(default_factory=list)
    requested_aspects: list[QueryAspect] = Field(default_factory=list)
    aspect_coverage: dict[str, float] = Field(default_factory=dict)


class AnswerClaim(RagModel):
    """One synthesized claim and the evidence citations that support it."""

    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)
    support: Literal["direct", "partial", "unsupported"] = "unsupported"


class CitationAnswer(RagModel):
    """Citation-verified natural-language answer produced by the query engine."""

    contract_version: str = "1.0"
    operation_id: str
    query: str
    answer: str
    status: Literal["ready", "not_ready", "degraded"]
    route: QueryRoute
    claims: list[AnswerClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    evidence: EvidenceBundle
    citation_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    synthesis_model: str | None = None
    warnings: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)



class ObservedCheck(RagModel):
    field: str
    status: str
    detail: str


class ClaimCheckResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    operation_id: str
    claim: str
    claim_type: ClaimType
    status: ClaimStatus
    observed_checks: list[ObservedCheck] = Field(default_factory=list)
    literature_support: list[EvidenceAssertion] = Field(default_factory=list)
    contradictory_evidence: list[EvidenceAssertion] = Field(default_factory=list)
    condition_mismatches: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recommended_revision: str | None = None


class ImportItemResult(RagModel):
    input_name: str
    source_id: str | None = None
    status: str
    import_mode: ImportMode | None = None
    passage_count: int = 0
    content_hash: str | None = None
    error_code: str | None = None
    message: str | None = None


class ImportResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    operation_id: str
    status: str
    items: list[ImportItemResult] = Field(default_factory=list)
    success: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    passage_count: int = 0
    process_dir: str
    warnings: list[str] = Field(default_factory=list)


class BuildQualityGate(RagModel):
    status: str
    source_count: int = 0
    parsed_source_count: int = 0
    passage_count: int = 0
    duplicate_rate: float = 0.0
    empty_passages: int = 0
    vector_count: int = 0
    dense_vector_count: int = 0
    sparse_vector_count: int = 0
    fts_count: int = 0
    assertion_count: int = 0
    page_locator_coverage: float = 0.0
    assertion_grounding_rate: float = 0.0
    orphan_graph_edges: int = 0
    assertion_binding_count: int = 0
    assertion_binding_coverage: float = 0.0
    invalid_binding_count: int = 0
    llamaindex_node_count: int = 0
    llamaindex_relation_count: int = 0
    production_index_valid: bool = False
    checks: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class BuildResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    operation_id: str
    status: str
    corpus_version: str | None = None
    graph_version: str | None = None
    embedding_version: str | None = None
    source_count: int = 0
    passage_count: int = 0
    assertion_count: int = 0
    rejected_assertion_count: int = 0
    quality_gate: BuildQualityGate
    process_dir: str
    warnings: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    stage_statuses: dict[str, str] = Field(default_factory=dict)
    error_code: str | None = None


class RagStatus(RagModel):
    contract_version: str = CONTRACT_VERSION
    ready: bool
    source_count: int
    passage_count: int
    assertion_count: int
    entity_count: int
    corpus_version: str | None = None
    graph_version: str | None = None
    embedding_version: str | None = None
    reranker_version: str | None = None
    qdrant_collection: str
    sqlite_path: str
    warnings: list[str] = Field(default_factory=list)


class DiagnosticCheck(RagModel):
    name: str
    status: str
    detail: str
    error_code: str | None = None


class DiagnosticResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    ok: bool
    checks: list[DiagnosticCheck]
    warnings: list[str] = Field(default_factory=list)


class InspectionResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    kind: Literal["source", "passage", "assertions"]
    identifier: str
    found: bool
    data: dict[str, Any] | list[dict[str, Any]] | None = None


class EvaluationCase(RagModel):
    case_id: str
    query: str
    relevant_passage_ids: list[str] = Field(default_factory=list)
    expected_route: QueryRoute | None = None
    expected_condition_match: str | None = None
    claim: str | None = None
    claim_type: ClaimType | None = None
    expected_claim_status: ClaimStatus | None = None
    expected_entities: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    required_source_languages: list[str] = Field(default_factory=list)
    must_avoid: list[str] = Field(default_factory=list)
    expected_status: Literal["ready", "partial", "not_ready"] | None = None
    expected_warnings_any: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=100)
    filters: RetrievalFilters | None = None
    run_context: RunAnalysisContext | None = None


class EvidenceSummary(RagModel):
    """Compact evidence item for CLI and evaluation reports."""

    source_id: str
    source_title: str | None = None
    passage_id: str
    locator: str | None = None
    relevance_score: float | None = None
    score_type: Literal["rerank", "fusion", "none"] = "none"
    summary: str


class EvaluationCaseResult(RagModel):
    case_id: str
    query: str = ""
    status: Literal["ready", "partial", "not_ready"] | None = None
    route: QueryRoute | None = None
    ranking_evaluated: bool = False
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    ndcg_at_k: float | None = None
    citation_completeness: float
    route_accuracy: float | None = None
    entity_coverage: float | None = None
    required_fields_accuracy: float | None = None
    source_language_accuracy: float | None = None
    status_accuracy: float | None = None
    warning_accuracy: float | None = None
    must_avoid_accuracy: float | None = None
    condition_match_accuracy: float | None = None
    latency_ms: float
    evidence: list[EvidenceSummary] = Field(default_factory=list)
    returned_passage_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EvaluationResult(RagModel):
    contract_version: str = CONTRACT_VERSION
    operation_id: str
    status: str
    cases: list[EvaluationCaseResult] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    output_path: str | None = None
    process_dir: str
