"""Query normalization, routing, dense/sparse recall, RRF, and bounded graph expansion."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
import unicodedata
from collections import defaultdict
from typing import Any, Literal

from rag.embedding.bge_m3 import BgeM3EmbeddingBackend
from rag.embedding.qwen_api import QwenApiEmbeddingBackend
from rag.config import RagSettings
from rag.evidence_policy import (
    aspect_hits_for_text,
    classify_evidence_role,
    infer_claim_context,
    section_quality_weight,
)
from rag.extractor import AliasRegistry
from rag.models import (
    DocumentType,
    EmbeddingBatch,
    EntityMatch,
    EntityType,
    ErrorCode,
    GraphFrameworkInfo,
    GraphGateDecision,
    QueryAspect,
    QueryGraphPlan,
    QueryRoute,
    QueryVariant,
    RunAnalysisContext,
    RagError,
    RetrievalFilters,
    RetrievalOutcome,
    SearchCandidate,
    SparseEmbedding,
    QueryEmbedding,
)
from rag.query.query_graph import EEGQueryGraphPlanner
from rag.query.query_understanding import EEGQueryAnalyzer
from rag.repository import RagRepository


class EmbeddingClient:
    """Compatibility facade over the selected embedding backend."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]")

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        if settings.embedding_backend in {"qwen_api", "openai_compatible"}:
            self._backend = QwenApiEmbeddingBackend(settings)
        else:
            self._backend = BgeM3EmbeddingBackend(settings)

    @property
    def version(self) -> str:
        return self._backend.version

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return dense vectors for legacy callers."""

        return (await self.encode_documents(texts)).dense_vectors

    async def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        return await self._backend.encode_documents(texts)

    async def encode_query(self, text: str) -> QueryEmbedding:
        return await self._backend.encode_query(text)

    @staticmethod
    def _validate_dimensions(vectors: list[list[float]]) -> None:
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1 or not dimensions or 0 in dimensions:
            raise RagError(
                ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                "embedding backend returned inconsistent dimensions",
            )

    @classmethod
    def _lexical_sparse(cls, text: str) -> SparseEmbedding:
        """Create a deterministic sparse vector for legacy injected test clients."""

        counts: dict[int, float] = {}
        for token in cls._TOKEN_RE.findall(text.casefold()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
            counts[index] = counts.get(index, 0.0) + 1.0
        norm = math.sqrt(sum(value * value for value in counts.values())) or 1.0
        items = sorted((index, value / norm) for index, value in counts.items())
        return SparseEmbedding(
            indices=[item[0] for item in items],
            values=[item[1] for item in items],
        )


class HybridRetriever:
    """One orchestration path for Dense, Sparse, RRF, and bounded graph recall."""

    def __init__(
        self,
        settings: RagSettings,
        repository: RagRepository,
        *,
        aliases: AliasRegistry | None = None,
        embedding_client: EmbeddingClient | None = None,
        graph_expander: Any | None = None,
        graph_planner: EEGQueryGraphPlanner | None = None,
        query_analyzer: EEGQueryAnalyzer | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.aliases = aliases or AliasRegistry()
        self.embedding_client = embedding_client or EmbeddingClient(settings)
        self.graph_expander = graph_expander
        self.graph_planner = graph_planner or EEGQueryGraphPlanner()
        self.query_analyzer = query_analyzer or EEGQueryAnalyzer()

    def normalize_query(self, query: str) -> str:
        normalized = unicodedata.normalize("NFKC", query)
        normalized = " ".join(normalized.split()).strip()
        return self.aliases.expand_query(normalized)

    _DOMAIN_MARKERS = (
        "eeg",
        "erp",
        "eeglab",
        "erplab",
        "electroencephal",
        "event-related potential",
        "brainwave",
        "p300",
        "n100",
        "n200",
        "n400",
        "p600",
        "mmn",
        "ern",
        "oddball",
        "electrode",
        "channel",
        "montage",
        "sampling rate",
        "epoch",
        "baseline",
        "artifact",
        "re-reference",
        "rereference",
        "filtering",
        "high-pass",
        "low-pass",
        "band-pass",
        "notch",
        "time-frequency",
        "power spectrum",
        "preprocess",
        "preprocessing",
        "脑电",
        "事件相关电位",
        "诱发电位",
        "电极",
        "导联",
        "通道",
        "采样率",
        "重采样",
        "降采样",
        "滤波",
        "高通",
        "低通",
        "带通",
        "陷波",
        "工频",
        "伪迹",
        "眼电",
        "肌电",
        "独立成分",
        "分段",
        "分期",
        "基线",
        "重参考",
        "平均参考",
        "时频",
        "频谱",
        "功率谱",
        "波幅",
        "潜伏期",
        "头皮地形图",
        "预处理",
        "去噪",
        "坏段",
        "坏导",
        "插值",
    )

    _TOOL_MARKERS = (
        "eeglab",
        "erplab",
        "pop_",
        "function",
        "parameter",
        "command",
        "how to",
        "workflow",
        "procedure",
        "步骤",
        "参数",
        "函数",
        "命令",
        "怎么用",
        "如何设置",
        "怎么设置",
        "操作",
        "流程",
        "方法",
    )

    def route_query(self, query: str) -> QueryRoute:
        folded = query.casefold()
        entity_matches = self.aliases.query_matches(query)
        is_domain_query = bool(entity_matches) or any(
            marker in folded for marker in self._DOMAIN_MARKERS
        )
        if self.settings.domain_gate_enabled and not is_domain_query:
            return QueryRoute.OUT_OF_DOMAIN
        if any(marker in folded for marker in self._TOOL_MARKERS):
            return QueryRoute.TOOL_DOCUMENTATION
        return QueryRoute.SCIENTIFIC_EVIDENCE

    def _graph_gate_decision(
        self,
        *,
        plan: QueryGraphPlan,
        seed_ids: list[str],
        query_matches: list[EntityMatch],
        requested_aspects: list[QueryAspect],
        fused: list[SearchCandidate],
    ) -> GraphGateDecision:
        """Evaluate the conditional GraphRAG gate after hybrid recall.

        Graph expansion is reserved for four cases: explicit relation reasoning,
        weak top hybrid relevance, missing requested evidence dimensions, or an
        otherwise insufficient hybrid evidence pool.  This keeps simple direct
        questions on the fast path while retaining graph recall for multi-hop EEG
        questions.
        """

        gate_pool = fused[: self.settings.graph_gate_candidate_window]
        covered_aspects = {
            hit
            for candidate in gate_pool
            for hit in candidate.metadata.get("aspect_hits", [])
        }
        missing_aspects = [
            aspect.value
            for aspect in requested_aspects
            if aspect.value not in covered_aspects
        ]
        top_rrf_score = gate_pool[0].rrf_score if gate_pool else 0.0
        supported_candidates = [
            candidate
            for candidate in gate_pool
            if any(
                source in candidate.retrieval_sources
                for source in ("bge_sparse", "fts")
            )
            or self._candidate_matches_entities(candidate, query_matches)
        ]
        multi_channel_candidate_count = sum(
            len(
                set(candidate.retrieval_sources).intersection(
                    {"dense", "bge_sparse", "fts"}
                )
            )
            >= 2
            for candidate in gate_pool
        )

        relation_query = bool(plan.requires_relation_reasoning)
        low_relevance = (
            not gate_pool
            or top_rrf_score < self.settings.graph_hybrid_min_top_rrf_score
        )
        hybrid_evidence_insufficient = (
            len(gate_pool) < self.settings.graph_hybrid_min_candidates
            or len(supported_candidates)
            < self.settings.graph_hybrid_min_supported_candidates
        )
        simple_fast_path = bool(
            self.settings.graph_skip_simple_single_entity_queries
            and len(query_matches) <= 1
            and not relation_query
            and not low_relevance
            and not missing_aspects
        )
        if simple_fast_path:
            # One strong, aspect-complete hit is sufficient for direct definition
            # questions; do not make them pay for graph expansion merely because
            # the candidate pool is intentionally small.
            hybrid_evidence_insufficient = False

        reasons: list[str] = []
        if relation_query:
            reasons.append("relation_query")
        if low_relevance:
            reasons.append("low_relevance")
        if missing_aspects:
            reasons.append("missing_critical_aspects")
        if hybrid_evidence_insufficient:
            reasons.append("hybrid_evidence_insufficient")

        should_run = bool(seed_ids) and bool(reasons)
        if reasons and not seed_ids:
            reasons.append("no_graph_seed")
            should_run = False

        return GraphGateDecision(
            should_run=should_run,
            reasons=list(dict.fromkeys(reasons)),
            relation_query=relation_query,
            low_relevance=low_relevance,
            hybrid_evidence_insufficient=hybrid_evidence_insufficient,
            simple_fast_path=simple_fast_path,
            missing_critical_aspects=missing_aspects,
            covered_aspects=sorted(covered_aspects),
            top_rrf_score=top_rrf_score,
            candidate_count=len(gate_pool),
            supported_candidate_count=len(supported_candidates),
            multi_channel_candidate_count=multi_channel_candidate_count,
        )

    def _should_run_graph(
        self,
        *,
        plan: QueryGraphPlan,
        seed_ids: list[str],
        query_matches: list[EntityMatch],
        requested_aspects: list[QueryAspect],
        fused: list[SearchCandidate],
        covered_aspects: set[str] | None = None,
    ) -> bool:
        """Compatibility boolean wrapper around the auditable graph gate."""

        del covered_aspects
        return self._graph_gate_decision(
            plan=plan,
            seed_ids=seed_ids,
            query_matches=query_matches,
            requested_aspects=requested_aspects,
            fused=fused,
        ).should_run

    async def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters | None = None,
        run_context: RunAnalysisContext | None = None,
        graph_strategy: Literal["auto", "fast", "graphrag"] = "auto",
    ) -> RetrievalOutcome:
        """Run aspect-aware Dense/Sparse/PropertyGraph retrieval.

        LlamaIndex owns the public retriever/workflow contracts; this method is
        the domain policy used by those adapters. The query is decomposed into a
        bounded set of multilingual variants so a Chinese multi-aspect question
        can retrieve direct English definition evidence instead of a single
        superficially related passage.
        """

        started = time.perf_counter()
        normalized = self.normalize_query(query)
        route = self.route_query(normalized)
        warnings: list[str] = []
        degraded: list[str] = []

        if route is QueryRoute.OUT_OF_DOMAIN:
            return RetrievalOutcome(
                normalized_query=normalized,
                route=route,
                warnings=[ErrorCode.OUT_OF_DOMAIN.value],
                timings={"retrieval_total_seconds": time.perf_counter() - started},
            )

        query_analysis_started = time.perf_counter()
        query_matches = self.aliases.query_matches(normalized)
        max_query_variants = self.settings.llamaindex_max_query_variants
        if graph_strategy == "fast":
            max_query_variants = min(
                max_query_variants,
                self.settings.fast_max_query_variants,
            )
        query_variants, requested_aspects = self.query_analyzer.analyze(
            query,
            normalized,
            route,
            query_matches,
            run_context,
            max_variants=max_query_variants,
        )
        if not self.settings.llamaindex_multi_query_enabled:
            query_variants = [QueryVariant(text=normalized, source="original")]
        query_analysis_elapsed = time.perf_counter() - query_analysis_started

        effective_filters = self._route_filters(filters, route)
        fast_recall_limit = (
            self.settings.fast_recall_per_channel_limit
            if graph_strategy == "fast"
            else None
        )
        recall_started = time.perf_counter()
        semantic_task = asyncio.create_task(
            self._semantic_variants(
                query_variants,
                effective_filters,
                per_channel_limit=fast_recall_limit,
            )
        )
        fts_task = asyncio.create_task(
            self._fts_variants(
                query_variants,
                effective_filters,
                per_variant_limit=fast_recall_limit,
            )
        )
        semantic_result, fts_result = await asyncio.gather(
            semantic_task, fts_task, return_exceptions=True
        )
        recall_elapsed = time.perf_counter() - recall_started

        dense_lists: list[tuple[QueryVariant, list[SearchCandidate]]] = []
        bge_sparse_lists: list[tuple[QueryVariant, list[SearchCandidate]]] = []
        fts_lists: list[tuple[QueryVariant, list[SearchCandidate]]] = []
        learned_sparse_active = self.settings.embedding_sparse_enabled
        if isinstance(semantic_result, Exception):
            semantic_error = self._as_rag_error(semantic_result, ErrorCode.QDRANT_UNAVAILABLE)
            warnings.append(semantic_error.code)
            degraded.append("dense")
            if learned_sparse_active:
                degraded.append("bge_sparse")
        else:
            dense_lists, bge_sparse_lists, semantic_degraded = semantic_result
            if semantic_degraded:
                degraded.extend(sorted(semantic_degraded))
                warnings.append(ErrorCode.QDRANT_UNAVAILABLE.value)
        if isinstance(fts_result, Exception):
            fts_error = self._as_rag_error(fts_result, ErrorCode.FTS_UNAVAILABLE)
            warnings.append(fts_error.code)
            degraded.append("fts")
        else:
            fts_lists = fts_result

        route_filter_was_implicit = filters is None or not filters.document_types
        no_recall = not any(
            items
            for groups in (dense_lists, bge_sparse_lists, fts_lists)
            for _, items in groups
        )
        if (
            no_recall
            and self.settings.route_document_filter_enabled
            and route_filter_was_implicit
        ):
            fallback_tasks: list[tuple[str, asyncio.Task[Any]]] = []
            if "dense" not in degraded and (
                not learned_sparse_active or "bge_sparse" not in degraded
            ):
                fallback_tasks.append((
                    "semantic",
                    asyncio.create_task(
                        self._semantic_variants(
                            query_variants,
                            filters,
                            per_channel_limit=fast_recall_limit,
                        )
                    ),
                ))
            if "fts" not in degraded:
                fallback_tasks.append((
                    "fts",
                    asyncio.create_task(
                        self._fts_variants(
                            query_variants,
                            filters,
                            per_variant_limit=fast_recall_limit,
                        )
                    ),
                ))
            if fallback_tasks:
                fallback_results = await asyncio.gather(
                    *(task for _, task in fallback_tasks), return_exceptions=True
                )
                for (name, _), result in zip(fallback_tasks, fallback_results, strict=True):
                    if isinstance(result, Exception):
                        continue
                    if name == "semantic":
                        dense_lists, bge_sparse_lists, semantic_degraded = result
                        if semantic_degraded:
                            degraded.extend(sorted(semantic_degraded))
                            warnings.append(ErrorCode.QDRANT_UNAVAILABLE.value)
                    else:
                        fts_lists = result
            if any(
                items
                for groups in (dense_lists, bge_sparse_lists, fts_lists)
                for _, items in groups
            ):
                effective_filters = filters
                warnings.append(ErrorCode.ROUTE_FILTER_FALLBACK.value)

        required_recall_channels = {"dense", "fts"}
        if learned_sparse_active:
            required_recall_channels.add("bge_sparse")
        if not any(
            items
            for groups in (dense_lists, bge_sparse_lists, fts_lists)
            for _, items in groups
        ) and required_recall_channels.issubset(set(degraded)):
            raise RagError(
                ErrorCode.INDEX_NOT_READY,
                "all configured dense/lexical recall channels are unavailable",
            )

        fusion_started = time.perf_counter()
        fused = self.rrf_fuse_variants(dense_lists, bge_sparse_lists, fts_lists)
        raw_fused_candidate_count = len(fused)
        fast_candidate_limit = 0
        if graph_strategy == "fast":
            # Fast mode keeps a very small fused pool. Apply the cheap explicit
            # EEG-target alignment before pruning so a lower-ranked P300/N200/
            # band passage cannot be discarded before the final reranker sees it.
            # This is a soft score adjustment only; generic EEG passages remain
            # eligible and no candidate is hard-filtered.
            fast_component_names, fast_frequency_bands = self._query_signal_targets(
                query_matches, run_context
            )
            fused = self._annotate_aspect_coverage(
                fused,
                requested_aspects,
                component_names=fast_component_names,
                frequency_bands=fast_frequency_bands,
            )
            fast_candidate_limit = max(
                self.settings.fast_candidate_limit,
                self.settings.rerank_selection_pool_size,
            )
            fused = self._fast_prune_candidates(
                fused,
                query_variants,
                limit=fast_candidate_limit,
            )
        fusion_elapsed = time.perf_counter() - fusion_started

        graph_seed_lookup_elapsed = 0.0
        if graph_strategy == "fast":
            # Fast retrieval deliberately avoids the passage->entity lookup used
            # only to seed graph traversal. Query entities remain in the plan for
            # audit/condition matching, but no property-graph work is prepared.
            seed_ids = list(
                dict.fromkeys(match.entity_id for match in query_matches)
            )[: self.settings.graph_max_seeds]
        else:
            graph_seed_started = time.perf_counter()
            supported_fused = [
                candidate
                for candidate in fused
                if any(
                    source in candidate.retrieval_sources
                    for source in ("bge_sparse", "fts")
                )
                or self._candidate_matches_entities(candidate, query_matches)
            ]
            passage_seed_ids = await self.repository.entity_ids_for_passages(
                [
                    candidate.passage_id
                    for candidate in supported_fused[: self.settings.graph_max_seeds]
                ]
            )
            seed_ids = list(
                dict.fromkeys([match.entity_id for match in query_matches] + passage_seed_ids)
            )[: self.settings.graph_max_seeds]
            graph_seed_lookup_elapsed = time.perf_counter() - graph_seed_started

        query_plan = self.graph_planner.plan(
            normalized,
            route,
            query_matches,
            run_context=run_context,
            max_depth=self.settings.graph_max_depth,
            max_query_variants=max_query_variants,
        ).model_copy(
            update={
                "seed_entity_ids": seed_ids,
                "query_variants": query_variants,
                "requested_aspects": requested_aspects,
            }
        )
        if graph_strategy != "fast":
            fused = self._annotate_aspect_coverage(
                fused,
                requested_aspects,
                component_names=query_plan.component_names,
                frequency_bands=query_plan.frequency_bands,
            )
        graph_gate = self._graph_gate_decision(
            plan=query_plan,
            seed_ids=seed_ids,
            query_matches=query_matches,
            requested_aspects=requested_aspects,
            fused=fused,
        )
        if graph_strategy == "fast":
            # Explicit fast mode is a hard no-GraphRAG latency contract. Keep
            # the gate diagnostics, but do not traverse or even prepare graph
            # candidates.
            graph_gate = graph_gate.model_copy(
                update={
                    "should_run": False,
                    "reasons": list(
                        dict.fromkeys(["strategy_fast_no_graphrag", *graph_gate.reasons])
                    ),
                }
            )
        elif graph_strategy == "graphrag":
            # Complex relation/multi-hop questions explicitly request graph
            # expansion. A missing seed is still a safe, auditable skip.
            forced_reasons = ["strategy_graphrag"]
            if not seed_ids:
                forced_reasons.append("no_graph_seed")
            graph_gate = graph_gate.model_copy(
                update={
                    "should_run": bool(seed_ids),
                    "reasons": list(dict.fromkeys([*forced_reasons, *graph_gate.reasons])),
                    "simple_fast_path": False,
                }
            )
        graph_should_run = graph_gate.should_run

        graph_paths: list[Any] = []
        graph_candidates: list[SearchCandidate] = []
        graph_limited = False
        graph_elapsed = 0.0
        graph_timed_out = False
        if graph_should_run:
            graph_started = time.perf_counter()
            try:
                if self.graph_expander is not None and self.settings.llamaindex_enabled:
                    graph_paths, graph_candidates, graph_limited = await asyncio.wait_for(
                        self.graph_expander.expand(
                            query_plan,
                            max_assertions=self.settings.graph_max_assertions,
                            max_paths=self.settings.graph_max_paths,
                            max_passages=min(
                                self.settings.graph_max_passages,
                                self.settings.graph_candidate_limit,
                            ),
                            filters=effective_filters,
                        ),
                        timeout=self.settings.graph_timeout_seconds,
                    )
                else:
                    graph_paths, graph_candidates, graph_limited = await asyncio.wait_for(
                        self.repository.graph_expand(
                            seed_ids,
                            max_assertions=self.settings.graph_max_assertions,
                            max_paths=self.settings.graph_max_paths,
                            max_passages=min(
                                self.settings.graph_max_passages,
                                self.settings.graph_candidate_limit,
                            ),
                            filters=effective_filters,
                        ),
                        timeout=self.settings.graph_timeout_seconds,
                    )
            except TimeoutError:
                graph_timed_out = True
                warnings.append(ErrorCode.GRAPH_TIMEOUT.value)
                degraded.append("graph")
            except Exception as exc:
                graph_error = self._as_rag_error(exc, ErrorCode.LLAMAINDEX_GRAPH_FAILED)
                warnings.append(graph_error.code)
                degraded.append("graph")
            finally:
                graph_elapsed = time.perf_counter() - graph_started
        if graph_limited:
            warnings.append(ErrorCode.GRAPH_LIMIT_REACHED.value)

        postprocess_started = time.perf_counter()
        if graph_candidates:
            merged = self.merge_candidates(fused, graph_candidates)
            # Only graph-added passages lack aspect annotations. Fast retrieval
            # and graph-skipped queries avoid this second full candidate pass.
            merged = self._annotate_aspect_coverage(
                merged,
                requested_aspects,
                component_names=query_plan.component_names,
                frequency_bands=query_plan.frequency_bands,
            )
        else:
            merged = fused
        merged = self._near_duplicate_penalty(merged)
        postprocess_elapsed = time.perf_counter() - postprocess_started
        aspect_coverage = {
            aspect.value: (
                1.0
                if any(aspect.value in item.metadata.get("aspect_hits", []) for item in merged)
                else 0.0
            )
            for aspect in requested_aspects
        }
        return RetrievalOutcome(
            normalized_query=normalized,
            route=route,
            candidates=merged,
            entity_matches=query_matches,
            graph_paths=graph_paths,
            query_plan=query_plan,
            framework_info=(
                self.graph_expander.framework_info()
                if self.graph_expander is not None and self.settings.llamaindex_enabled
                else GraphFrameworkInfo(framework="legacy", property_graph_backend="sqlite")
            ),
            warnings=list(dict.fromkeys(warnings)),
            degraded_components=list(dict.fromkeys(degraded)),
            timings={
                "query_analysis_seconds": query_analysis_elapsed,
                "recall_seconds": recall_elapsed,
                "fusion_seconds": fusion_elapsed,
                "graph_seed_lookup_seconds": graph_seed_lookup_elapsed,
                "postprocess_seconds": postprocess_elapsed,
                "raw_fused_candidate_count": float(raw_fused_candidate_count),
                "fast_candidate_limit": float(fast_candidate_limit),
                "post_prune_candidate_count": float(len(fused)),
                "graph_seconds": graph_elapsed,
                "graph_timeout_budget_seconds": self.settings.graph_timeout_seconds,
                "graph_skipped": 0.0 if graph_should_run else 1.0,
                "graph_timed_out": 1.0 if graph_timed_out else 0.0,
                "graph_gate_relation_query": 1.0 if graph_gate.relation_query else 0.0,
                "graph_gate_low_relevance": 1.0 if graph_gate.low_relevance else 0.0,
                "graph_gate_hybrid_insufficient": (
                    1.0 if graph_gate.hybrid_evidence_insufficient else 0.0
                ),
                "graph_gate_simple_fast_path": (
                    1.0 if graph_gate.simple_fast_path else 0.0
                ),
                "graph_gate_missing_aspect_count": float(
                    len(graph_gate.missing_critical_aspects)
                ),
                "graph_gate_top_rrf_score": graph_gate.top_rrf_score,
                "graph_strategy_fast": 1.0 if graph_strategy == "fast" else 0.0,
                "graph_strategy_forced": 1.0 if graph_strategy == "graphrag" else 0.0,
                "retrieval_total_seconds": time.perf_counter() - started,
                "query_variant_count": float(len(query_variants)),
            },
            query_variants=query_variants,
            requested_aspects=requested_aspects,
            aspect_coverage=aspect_coverage,
            graph_gate=graph_gate,
        )

    def _route_filters(
        self,
        filters: RetrievalFilters | None,
        route: QueryRoute,
    ) -> RetrievalFilters | None:
        if not self.settings.route_document_filter_enabled:
            return filters
        allowed = (
            {DocumentType.TOOL_DOCUMENTATION}
            if route is QueryRoute.TOOL_DOCUMENTATION
            else {
                DocumentType.PAPER,
                DocumentType.TEXTBOOK,
                DocumentType.COURSE_MATERIAL,
            }
        )
        if filters is None:
            return RetrievalFilters(document_types=sorted(allowed, key=lambda item: item.value))
        requested = set(filters.document_types)
        selected = allowed if not requested else allowed & requested
        if requested and not selected:
            return filters.model_copy(
                update={
                    "document_types": [],
                    "source_ids": ["__rag_route_filter_no_match__"],
                }
            )
        return filters.model_copy(
            update={"document_types": sorted(selected, key=lambda item: item.value)}
        )

    @staticmethod
    def _candidate_matches_entities(
        candidate: SearchCandidate,
        matches: list[EntityMatch],
    ) -> bool:
        folded = candidate.text.casefold()
        return any(
            match.canonical_name.casefold() in folded
            or match.matched_text.casefold() in folded
            for match in matches
        )

    async def _dense(
        self,
        normalized_query: str,
        filters: RetrievalFilters | None,
    ) -> list[SearchCandidate]:
        vectors = await self.embedding_client.embed([normalized_query])
        return await self.repository.dense_candidates(
            vectors[0],
            self.settings.dense_candidate_limit,
            filters,
        )

    async def _sparse(
        self,
        normalized_query: str,
        filters: RetrievalFilters | None,
    ) -> list[SearchCandidate]:
        return await self.repository.sparse_search(
            normalized_query,
            self.settings.sparse_candidate_limit,
            filters,
        )

    async def _semantic_variants(
        self,
        variants: list[QueryVariant],
        filters: RetrievalFilters | None,
        *,
        per_channel_limit: int | None = None,
    ) -> tuple[
        list[tuple[QueryVariant, list[SearchCandidate]]],
        list[tuple[QueryVariant, list[SearchCandidate]]],
        set[str],
    ]:
        """Encode query variants once and fan out to configured vector channels."""

        if not variants:
            return [], [], set()
        texts = [variant.text for variant in variants]
        if hasattr(self.embedding_client, "encode_documents"):
            batch = await self.embedding_client.encode_documents(texts)
            dense_vectors = batch.dense_vectors
            sparse_vectors = batch.sparse_vectors
        else:
            dense_vectors = await self.embedding_client.embed(texts)
            sparse_vectors = (
                [EmbeddingClient._lexical_sparse(text) for text in texts]
                if self.settings.embedding_sparse_enabled
                else []
            )
        dense_limit = min(
            self.settings.dense_candidate_limit,
            self.settings.llamaindex_query_fusion_num_queries * 12,
        )
        sparse_limit = min(
            self.settings.bge_sparse_candidate_limit,
            self.settings.llamaindex_query_fusion_num_queries * 12,
        )
        if per_channel_limit is not None:
            dense_limit = min(dense_limit, per_channel_limit)
            sparse_limit = min(sparse_limit, per_channel_limit)
        dense_calls = [
            self.repository.dense_candidates(vector, dense_limit, filters)
            for vector in dense_vectors
        ]
        sparse_calls = (
            [
                self.repository.bge_sparse_candidates(vector, sparse_limit, filters)
                for vector in sparse_vectors
            ]
            if self.settings.embedding_sparse_enabled
            else []
        )
        # Dense and learned-sparse are failure-isolated. Qwen API deployments do
        # not create a learned-sparse channel; SQLite FTS supplies lexical recall.
        dense_raw = await asyncio.gather(*dense_calls, return_exceptions=True)
        sparse_raw = (
            await asyncio.gather(*sparse_calls, return_exceptions=True)
            if sparse_calls
            else []
        )
        dense_failed = any(isinstance(result, Exception) for result in dense_raw)
        sparse_failed = self.settings.embedding_sparse_enabled and (
            len(sparse_vectors) != len(variants)
            or any(isinstance(result, Exception) for result in sparse_raw)
        )
        dense_results = [
            [] if isinstance(result, Exception) else result for result in dense_raw
        ]
        sparse_results = (
            [[] for _ in variants]
            if not self.settings.embedding_sparse_enabled
            else [
                [] if isinstance(result, Exception) else result for result in sparse_raw
            ]
        )
        degraded = {
            channel
            for channel, failed in (
                ("dense", dense_failed),
                ("bge_sparse", sparse_failed),
            )
            if failed
        }
        return (
            self._annotate_variant_results(variants, dense_results),
            self._annotate_variant_results(variants, sparse_results),
            degraded,
        )

    async def _dense_variants(
        self,
        variants: list[QueryVariant],
        filters: RetrievalFilters | None,
    ) -> list[tuple[QueryVariant, list[SearchCandidate]]]:
        dense, _, _ = await self._semantic_variants(variants, filters)
        return dense

    async def _fts_variants(
        self,
        variants: list[QueryVariant],
        filters: RetrievalFilters | None,
        *,
        per_variant_limit: int | None = None,
    ) -> list[tuple[QueryVariant, list[SearchCandidate]]]:
        if not variants:
            return []
        limit = min(
            self.settings.fts_candidate_limit,
            self.settings.llamaindex_query_fusion_num_queries * 10,
        )
        if per_variant_limit is not None:
            limit = min(limit, per_variant_limit)
        calls = [
            self.repository.fts_search(variant.text, limit, filters)
            for variant in variants
        ]
        return self._annotate_variant_results(variants, await asyncio.gather(*calls))

    async def _sparse_variants(
        self,
        variants: list[QueryVariant],
        filters: RetrievalFilters | None,
    ) -> list[tuple[QueryVariant, list[SearchCandidate]]]:
        """Legacy name for the SQLite FTS channel."""

        return await self._fts_variants(variants, filters)

    @staticmethod
    def _annotate_variant_results(
        variants: list[QueryVariant],
        results: list[list[SearchCandidate]],
    ) -> list[tuple[QueryVariant, list[SearchCandidate]]]:
        output: list[tuple[QueryVariant, list[SearchCandidate]]] = []
        for variant, candidates in zip(variants, results, strict=True):
            annotated: list[SearchCandidate] = []
            for candidate in candidates:
                item = candidate.model_copy(deep=True)
                item.metadata = {
                    **item.metadata,
                    "retrieval_query": variant.text,
                    "query_variant_source": variant.source,
                    "query_variant_aspect": (
                        variant.aspect.value if variant.aspect is not None else None
                    ),
                    "query_variant_weight": variant.weight,
                }
                annotated.append(item)
            output.append((variant, annotated))
        return output

    @staticmethod
    def _fast_prune_candidates(
        candidates: list[SearchCandidate],
        variants: list[QueryVariant],
        *,
        limit: int,
    ) -> list[SearchCandidate]:
        """Bound the fast-path RRF union without losing query-variant coverage.

        One strongest hit for every retained query variant is reserved first;
        the remaining slots are filled by global RRF order. This replaces the
        old behavior where more than one hundred passages could enter duplicate
        analysis even though only a small rerank pool was ever consumed.
        """

        if len(candidates) <= limit:
            return candidates

        selected: list[SearchCandidate] = []
        selected_ids: set[str] = set()

        # Reserve one candidate for each explicit EEG target detected during
        # pre-prune aspect annotation. This closes the gap where fast mode keeps
        # only original + measurement/condition variants and therefore has no
        # COMPONENT-labelled variant from which to reserve P300/N200/theta/alpha.
        target_names: list[str] = []
        for candidate in candidates:
            raw_targets = candidate.metadata.get("query_signal_target_names", [])
            if not isinstance(raw_targets, (list, tuple, set)):
                continue
            for target in raw_targets:
                value = str(target)
                if value and value not in target_names:
                    target_names.append(value)
        for target in target_names:
            for candidate in candidates:
                raw_hits = candidate.metadata.get("query_signal_target_hits", [])
                hits = (
                    {str(value) for value in raw_hits}
                    if isinstance(raw_hits, (list, tuple, set))
                    else set()
                )
                if target in hits and candidate.passage_id not in selected_ids:
                    selected.append(candidate)
                    selected_ids.add(candidate.passage_id)
                    break
            if len(selected) >= limit:
                return selected

        for variant in variants:
            for candidate in candidates:
                hits = candidate.metadata.get("query_variant_hits", [])
                if not isinstance(hits, list):
                    continue
                matched = any(
                    isinstance(hit, dict) and hit.get("variant") == variant.text
                    for hit in hits
                )
                if matched and candidate.passage_id not in selected_ids:
                    selected.append(candidate)
                    selected_ids.add(candidate.passage_id)
                    break
            if len(selected) >= limit:
                return selected

        for candidate in candidates:
            if candidate.passage_id in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.passage_id)
            if len(selected) >= limit:
                break
        return selected

    def rrf_fuse_variants(
        self,
        dense_lists: list[tuple[QueryVariant, list[SearchCandidate]]],
        bge_sparse_lists: list[tuple[QueryVariant, list[SearchCandidate]]],
        fts_lists: list[tuple[QueryVariant, list[SearchCandidate]]] | None = None,
    ) -> list[SearchCandidate]:
        """Weighted reciprocal-rank fusion across three independent recall channels."""

        fts_lists = fts_lists or []
        channel_groups = (
            ("dense", dense_lists, self.settings.dense_rrf_weight),
            ("bge_sparse", bge_sparse_lists, self.settings.bge_sparse_rrf_weight),
            ("fts", fts_lists, self.settings.fts_rrf_weight),
        )
        merged: dict[str, SearchCandidate] = {}
        variant_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source_name, groups, channel_weight in channel_groups:
            for variant_index, (variant, candidates) in enumerate(groups):
                source_weight = variant.weight * channel_weight
                for rank, candidate in enumerate(candidates, start=1):
                    existing = merged.get(candidate.passage_id)
                    if existing is None:
                        existing = candidate.model_copy(deep=True)
                        existing.retrieval_sources = []
                        existing.rrf_score = 0.0
                        merged[candidate.passage_id] = existing
                    if source_name not in existing.retrieval_sources:
                        existing.retrieval_sources.append(source_name)
                    existing.rrf_score += source_weight / (self.settings.rrf_k + rank)
                    if source_name == "dense":
                        if existing.dense_rank is None or rank < existing.dense_rank:
                            existing.dense_rank = rank
                            existing.dense_score = candidate.dense_score
                    elif source_name == "bge_sparse":
                        if existing.bge_sparse_rank is None or rank < existing.bge_sparse_rank:
                            existing.bge_sparse_rank = rank
                            existing.bge_sparse_score = candidate.bge_sparse_score
                    else:
                        if existing.fts_rank is None or rank < existing.fts_rank:
                            existing.fts_rank = rank
                            existing.fts_score = candidate.fts_score
                            existing.sparse_rank = rank
                            existing.sparse_score = candidate.fts_score
                            existing.matched_terms = candidate.matched_terms
                    variant_hits[candidate.passage_id].append({
                        "source": source_name,
                        "variant_index": variant_index,
                        "variant": variant.text,
                        "aspect": variant.aspect.value if variant.aspect else None,
                        "weight": source_weight,
                        "rank": rank,
                    })
        for passage_id, candidate in merged.items():
            candidate.metadata = {
                **candidate.metadata,
                "query_variant_hits": variant_hits[passage_id],
                "query_variant_hit_count": len(variant_hits[passage_id]),
            }
        return sorted(merged.values(), key=lambda item: (-item.rrf_score, item.passage_id))

    @staticmethod
    def _query_signal_targets(
        query_matches: list[EntityMatch],
        run_context: RunAnalysisContext | None,
    ) -> tuple[list[str], list[str]]:
        """Return explicit ERP-component/frequency targets before graph planning.

        Fast pruning happens before the normal QueryGraphPlan is built. Mirror
        only the planner's target extraction here so target alignment can protect
        relevant passages without changing query decomposition or graph behavior.
        """

        component_names = list(
            dict.fromkeys(
                match.canonical_name
                for match in query_matches
                if match.entity_type is EntityType.ERP_COMPONENT
            )
        )
        frequency_bands = list(
            dict.fromkeys(
                match.canonical_name
                for match in query_matches
                if match.entity_type is EntityType.FREQUENCY_BAND
            )
        )
        if run_context is not None:
            if run_context.focus_components:
                component_names = list(
                    dict.fromkeys([*run_context.focus_components, *component_names])
                )
            else:
                component_value = run_context.erp_results.get("component")
                if component_value:
                    component_names = list(
                        dict.fromkeys([*component_names, str(component_value)])
                    )
            if run_context.focus_frequency_bands:
                frequency_bands = list(
                    dict.fromkeys(
                        [*run_context.focus_frequency_bands, *frequency_bands]
                    )
                )
        return component_names, frequency_bands

    _GENERIC_ERP_LABEL_RE = re.compile(
        r"(?<![A-Za-z0-9])([PNpn])\s*(\d{2,3})([A-Za-z]?)(?![A-Za-z0-9])"
    )
    _TARGET_ALIGNMENT_VERSION = "explicit-eeg-target-alignment-v1"
    _TARGET_MATCH_MIN_FACTOR = 1.08
    _TARGET_MATCH_MAX_FACTOR = 1.12
    _TARGET_CONFLICT_FACTOR = 0.82

    def _signal_target_alignment(
        self,
        text: str,
        *,
        component_names: list[str],
        frequency_bands: list[str],
    ) -> tuple[list[str], list[str], list[str], float, str]:
        """Classify a passage as target match, neutral, or explicit conflict.

        A target match receives a small RRF boost. A passage that explicitly
        names another ERP component/frequency band while missing every requested
        target receives a soft penalty. Generic EEG/ERP text stays neutral.
        """

        target_specs: list[tuple[EntityType, str]] = [
            *((EntityType.ERP_COMPONENT, name) for name in component_names),
            *((EntityType.FREQUENCY_BAND, name) for name in frequency_bands),
        ]
        if not target_specs:
            return [], [], [], 1.0, "not_applicable"

        mentions = self.aliases.query_matches(text)
        candidate_by_type: dict[EntityType, set[str]] = defaultdict(set)
        for match in mentions:
            if match.entity_type in {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}:
                candidate_by_type[match.entity_type].add(match.canonical_name)

        candidate_labels: set[str] = {
            name
            for values in candidate_by_type.values()
            for name in values
        }
        for match in self._GENERIC_ERP_LABEL_RE.finditer(text):
            candidate_labels.add(
                f"{match.group(1).upper()}{match.group(2)}{match.group(3).upper()}"
            )

        target_hits: list[str] = []
        target_names: list[str] = []
        for entity_type, target_name in target_specs:
            if target_name not in target_names:
                target_names.append(target_name)
            compatible: set[str] = {target_name}
            aliases = self.aliases.by_type.get(entity_type, {}).get(target_name, [])
            for term in [target_name, *aliases]:
                normalized = self.aliases.normalize(term)
                if normalized is not None and normalized[0] is entity_type:
                    compatible.add(normalized[1])
            if entity_type is EntityType.ERP_COMPONENT:
                for term in self.query_analyzer._ERP_SYNONYMS.get(  # noqa: SLF001
                    target_name, (target_name,)
                ):
                    normalized = self.aliases.normalize(term)
                    if normalized is not None and normalized[0] is entity_type:
                        compatible.add(normalized[1])
            if candidate_by_type.get(entity_type, set()).intersection(compatible):
                target_hits.append(target_name)
                continue
            if re.search(
                rf"(?<![A-Za-z0-9]){re.escape(target_name)}(?![A-Za-z0-9])",
                text,
                re.IGNORECASE,
            ):
                target_hits.append(target_name)

        if target_hits:
            coverage = len(set(target_hits)) / max(1, len(target_names))
            factor = self._TARGET_MATCH_MIN_FACTOR + (
                self._TARGET_MATCH_MAX_FACTOR - self._TARGET_MATCH_MIN_FACTOR
            ) * coverage
            return (
                target_names,
                list(dict.fromkeys(target_hits)),
                sorted(candidate_labels),
                factor,
                "match",
            )
        if candidate_labels:
            return (
                target_names,
                [],
                sorted(candidate_labels),
                self._TARGET_CONFLICT_FACTOR,
                "conflict",
            )
        return target_names, [], [], 1.0, "neutral"

    def _annotate_aspect_coverage(
        self,
        candidates: list[SearchCandidate],
        aspects: list[QueryAspect],
        *,
        component_names: list[str] | None = None,
        frequency_bands: list[str] | None = None,
    ) -> list[SearchCandidate]:
        if not aspects:
            return candidates
        result: list[SearchCandidate] = []
        for candidate in candidates:
            item = candidate.model_copy(deep=True)
            graph_assertion = item.metadata.get("graph_assertion", {})
            assertion_component = (
                graph_assertion.get("erp_component_or_band")
                if isinstance(graph_assertion, dict)
                else None
            )
            coverage_text = " ".join(
                str(value)
                for value in [
                    item.text,
                    *item.matched_terms,
                    assertion_component,
                ]
                if value
            )
            hits = self.query_analyzer.aspect_hits(
                coverage_text,
                aspects,
                component_names=component_names or [],
                frequency_bands=frequency_bands or [],
            )
            hits = list(
                dict.fromkeys(
                    [
                        *hits,
                        *aspect_hits_for_text(
                            item.text,
                            aspects,
                            section_title=item.section_title,
                        ),
                    ]
                )
            )
            evidence_role = classify_evidence_role(item.text, item.section_title)
            (
                target_names,
                target_hits,
                candidate_signal_targets,
                target_factor,
                target_alignment,
            ) = self._signal_target_alignment(
                coverage_text,
                component_names=component_names or [],
                frequency_bands=frequency_bands or [],
            )
            item.metadata = {
                **item.metadata,
                "requested_aspects": [aspect.value for aspect in aspects],
                "aspect_hits": [aspect.value for aspect in hits],
                "aspect_coverage": len(hits) / len(aspects),
                "evidence_role": evidence_role.value,
                "claim_context_hint": infer_claim_context(item.section_title, item.text),
                "section_quality_weight": section_quality_weight(
                    item.section_title, item.text
                ),
                "query_signal_target_alignment_version": self._TARGET_ALIGNMENT_VERSION,
                "query_signal_target_names": target_names,
                "query_signal_target_hits": target_hits,
                "candidate_signal_targets": candidate_signal_targets,
                "query_signal_target_alignment": target_alignment,
                "query_signal_target_rrf_factor": target_factor,
            }
            # Coverage and explicit target alignment are deliberately small,
            # query-time-only RRF adjustments. They protect direct target evidence
            # from finite fast-path pruning while leaving generic EEG evidence in
            # the pool and only soft-penalizing explicit conflicting components.
            item.rrf_score *= (1.0 + 0.18 * len(hits)) * target_factor
            result.append(item)
        return sorted(
            result,
            key=lambda item: (-item.rrf_score, -item.graph_score, item.passage_id),
        )

    def rrf_fuse(
        self,
        dense: list[SearchCandidate],
        sparse: list[SearchCandidate],
    ) -> list[SearchCandidate]:
        """Fuse ranks using sum(1 / (k + rank)); larger RRF scores are better."""
        variant = QueryVariant(text="legacy", source="original")
        return self.rrf_fuse_variants(
            [(variant, dense)], [], [(variant, sparse)]
        )

    def merge_candidates(
        self,
        fused: list[SearchCandidate],
        graph: list[SearchCandidate],
    ) -> list[SearchCandidate]:
        """Fuse graph as a third rank list; raw path scores never share the RRF scale."""

        merged = {candidate.passage_id: candidate.model_copy(deep=True) for candidate in fused}
        # Keep graph-only recall bounded, but permit at least one graph result to
        # rescue a relation query when lexical/vector recall misses the exact
        # evidence passage. The reranker and relevance gate still decide whether
        # that candidate is returned to the caller.
        graph_only_limit = (
            min(
                len(graph),
                max(
                    3,
                    int(
                        math.ceil(
                            self.settings.rerank_candidate_limit
                            * self.settings.llamaindex_graph_only_candidate_ratio
                        )
                    ),
                ),
            )
            if graph
            else 0
        )
        graph_only_added = 0
        ranked_graph = sorted(graph, key=lambda item: (-item.graph_score, item.passage_id))
        for rank, candidate in enumerate(ranked_graph, start=1):
            existing = merged.get(candidate.passage_id)
            if existing is None:
                if graph_only_added >= graph_only_limit:
                    continue
                graph_only_added += 1
                existing = candidate.model_copy(deep=True)
                existing.rrf_score = 0.0
                merged[candidate.passage_id] = existing
            if "graph" not in existing.retrieval_sources:
                existing.retrieval_sources.append("graph")
            existing.graph_rank = rank
            existing.graph_score = max(existing.graph_score, candidate.graph_score)
            existing.rrf_score += (
                self.settings.graph_rrf_weight / (self.settings.rrf_k + rank)
            )
        return sorted(
            merged.values(),
            key=lambda item: (-item.rrf_score, -item.graph_score, item.passage_id),
        )

    _DUPLICATE_TOKEN_RE = re.compile(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff]")

    @classmethod
    def _near_duplicate_penalty(
        cls, candidates: list[SearchCandidate]
    ) -> list[SearchCandidate]:
        """Apply a cheap overlap penalty for near-duplicate passages.

        The previous implementation ran ``difflib.SequenceMatcher`` over up to
        2,000 characters for every same-source candidate pair. With a fused pool
        around 100 passages this could dominate retrieval latency by tens of
        seconds. Here we preserve the same intent using bounded 3-token shingles
        and containment overlap. The work is deterministic, local, and cheap.
        """

        accepted: list[SearchCandidate] = []
        signatures_by_source: dict[str, list[frozenset[str]]] = defaultdict(list)
        for candidate in candidates:
            adjusted = candidate.model_copy(deep=True)
            tokens = cls._DUPLICATE_TOKEN_RE.findall(
                unicodedata.normalize("NFKC", adjusted.text).casefold()
            )[:320]
            signature = frozenset(
                "\x1f".join(tokens[index:index + 3])
                for index in range(max(0, len(tokens) - 2))
            )
            if signature:
                for previous_signature in signatures_by_source[adjusted.source_id]:
                    denominator = min(len(signature), len(previous_signature))
                    if denominator == 0:
                        continue
                    overlap = len(signature.intersection(previous_signature)) / denominator
                    if overlap >= 0.88:
                        adjusted.rrf_score *= 0.6
                        adjusted.metadata = {
                            **adjusted.metadata,
                            "near_duplicate_penalty": overlap,
                            "near_duplicate_method": "token_shingle_containment_v1",
                        }
                        break
                signatures_by_source[adjusted.source_id].append(signature)
            accepted.append(adjusted)
        return sorted(
            accepted,
            key=lambda item: (-item.rrf_score, -item.graph_score, item.passage_id),
        )

    @staticmethod
    def _as_rag_error(error: BaseException, default: ErrorCode) -> RagError:
        if isinstance(error, RagError):
            return error
        return RagError(default, str(error) or default.value)
