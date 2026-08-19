"""Finite-candidate qwen3-rerank adapter with deterministic condition-aware fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import Any

import httpx

from rag.reranker.reranker_bge_v2_m3 import BgeV2M3RerankerBackend
from rag.checkpoint import PersistentCache
from rag.component_context import (
    ComponentMatchKind,
    classify_component_contexts,
    component_match_kind,
    infer_component_intent,
)
from rag.config import RagSettings
from rag.evidence_policy import classify_evidence_role, infer_claim_context, section_quality_weight
logger = logging.getLogger(__name__)


from rag.models import (
    ComponentContext,
    ErrorCode,
    QueryRoute,
    RagError,
    RunAnalysisContext,
    SearchCandidate,
)


class PassageReranker:
    """Rerank existing passages only; never generates or rewrites evidence."""

    component_policy_version = "component-context-v3-evidence-quality"

    def __init__(
        self,
        settings: RagSettings,
        *,
        cache: PersistentCache | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache or PersistentCache(settings)
        self._local_backend = BgeV2M3RerankerBackend(settings)

    @property
    def version(self) -> str:
        if not self.settings.reranker_enabled or self.settings.reranker_backend == "disabled":
            return "rrf-condition-rules-v4"
        if self.settings.reranker_backend == "openai_compatible":
            return self.settings.reranker_model
        return self._local_backend.version

    async def rerank(
        self,
        query: str,
        candidates: list[SearchCandidate],
        *,
        top_k: int,
        route: QueryRoute,
        run_context: RunAnalysisContext | None = None,
    ) -> tuple[list[SearchCandidate], list[str], list[str]]:
        # RagService passes a query-time pool (normally 20). The final public
        # top-k is applied only after directness, aspect-first selection, and
        # source diversity, so do not truncate the pool a second time here.
        limited = candidates[:top_k]
        if not limited:
            return [], [], []
        if self.settings.reranker_enabled and self.settings.reranker_backend != "disabled":
            cache_key = self._cache_key(query, limited)
            cached = self._load_cached_ranking(cache_key, limited)
            if cached is not None:
                return cached[:top_k], [], []
            try:
                if self.settings.reranker_backend == "openai_compatible":
                    ranked = await self._api_rerank(query, limited)
                else:
                    scores = await self._local_backend.score(
                        query,
                        [self._structured_document(item) for item in limited],
                    )
                    ranked = []
                    for candidate, score in zip(limited, scores, strict=True):
                        item = candidate.model_copy(deep=True)
                        item.rerank_score = float(score)
                        item.metadata = {
                            **item.metadata,
                            "reranker_backend": "bge_v2_m3_local",
                            "reranker_model": self._local_backend.version,
                        }
                        ranked.append(item)
                    ranked.sort(
                        key=lambda item: (
                            -(item.rerank_score if item.rerank_score is not None else float("-inf")),
                            -item.rrf_score,
                            item.passage_id,
                        )
                    )
                ranked = self._apply_component_context_policy(query, ranked)
                ranked = self._apply_evidence_quality_policy(ranked)
                self._store_cached_ranking(cache_key, ranked)
                return ranked[:top_k], [], []
            except RagError as exc:
                logger.warning(
                    "Reranker degraded; backend=%s model=%s endpoint=%s code=%s message=%s",
                    self.settings.reranker_backend,
                    self.settings.reranker_model,
                    self.settings.reranker_endpoint,
                    exc.code,
                    exc.message,
                )
        fallback = self._rule_rerank(query, limited, route, run_context)
        fallback = self._apply_component_context_policy(query, fallback)
        fallback = self._apply_evidence_quality_policy(fallback)
        warnings = (
            [ErrorCode.RERANK_DEGRADED.value]
            if self.settings.reranker_enabled
            else []
        )
        degraded = ["reranker"] if self.settings.reranker_enabled else []
        return fallback[:top_k], warnings, degraded

    def _cache_key(self, query: str, candidates: list[SearchCandidate]) -> str:
        return self.cache.key(
            "reranker",
            {
                "version": self.version,
                "component_policy_version": self.component_policy_version,
                "component_policy": {
                    "enabled": self.settings.component_context_constraints_enabled,
                    "match_boost": self.settings.component_context_match_boost,
                    "generic_weight": self.settings.component_context_generic_weight,
                    "soft_mismatch_weight": (
                        self.settings.component_context_soft_mismatch_weight
                    ),
                    "strict_mismatch_weight": (
                        self.settings.component_context_strict_mismatch_weight
                    ),
                },
                "query": query,
                "candidates": [
                    {
                        "passage_id": candidate.passage_id,
                        "text_hash": hashlib.sha256(candidate.text.encode("utf-8")).hexdigest(),
                        "structure_hash": hashlib.sha256(
                            json.dumps(
                                self._rerank_metadata(candidate),
                                ensure_ascii=False,
                                sort_keys=True,
                            ).encode("utf-8")
                        ).hexdigest(),
                    }
                    for candidate in candidates
                ],
            },
        )

    def _load_cached_ranking(
        self,
        cache_key: str,
        candidates: list[SearchCandidate],
    ) -> list[SearchCandidate] | None:
        payload = self.cache.get("reranker", cache_key)
        if not isinstance(payload, dict) or not isinstance(payload.get("scores"), list):
            return None
        score_by_id: dict[str, dict[str, Any]] = {}
        try:
            for cached_item in payload["scores"]:
                if not isinstance(cached_item, dict):
                    return None
                passage_id = str(cached_item["passage_id"])
                score_by_id[passage_id] = {
                    "score": float(cached_item["score"]),
                    "raw_score": float(cached_item.get("raw_score", cached_item["score"])),
                    "component_context": cached_item.get("component_context"),
                    "component_contexts": cached_item.get("component_contexts", []),
                    "requested_component_context": cached_item.get(
                        "requested_component_context"
                    ),
                    "compatible_component_contexts": cached_item.get(
                        "compatible_component_contexts", []
                    ),
                    "component_match_kind": cached_item.get("component_match_kind"),
                    "component_context_multiplier": float(
                        cached_item.get("component_context_multiplier", 1.0)
                    ),
                    "evidence_role": cached_item.get("evidence_role", "background"),
                    "claim_context_hint": cached_item.get("claim_context_hint", "background"),
                    "section_quality_weight": float(
                        cached_item.get("section_quality_weight", 1.0)
                    ),
                    "evidence_quality_multiplier": float(
                        cached_item.get("evidence_quality_multiplier", 1.0)
                    ),
                }
        except (KeyError, TypeError, ValueError):
            self.cache.delete("reranker", cache_key)
            return None
        if set(score_by_id) != {candidate.passage_id for candidate in candidates}:
            return None
        ranked: list[SearchCandidate] = []
        for candidate in candidates:
            cached_item = score_by_id[candidate.passage_id]
            item = candidate.model_copy(deep=True)
            item.rerank_score = float(cached_item["score"])
            item.metadata = {
                **item.metadata,
                "raw_rerank_score": cached_item["raw_score"],
                "component_context": cached_item["component_context"],
                "component_contexts": cached_item["component_contexts"],
                "requested_component_context": cached_item[
                    "requested_component_context"
                ],
                "compatible_component_contexts": cached_item[
                    "compatible_component_contexts"
                ],
                "component_match_kind": cached_item["component_match_kind"],
                "component_context_multiplier": cached_item[
                    "component_context_multiplier"
                ],
                "component_policy_version": self.component_policy_version,
                "evidence_role": cached_item["evidence_role"],
                "claim_context_hint": cached_item["claim_context_hint"],
                "section_quality_weight": cached_item["section_quality_weight"],
                "evidence_quality_multiplier": cached_item[
                    "evidence_quality_multiplier"
                ],
            }
            ranked.append(item)
        return sorted(
            ranked,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -item.rrf_score,
                item.passage_id,
            ),
        )

    def _store_cached_ranking(
        self,
        cache_key: str,
        ranked: list[SearchCandidate],
    ) -> None:
        self.cache.set(
            "reranker",
            cache_key,
            {
                "model": self.settings.reranker_model,
                "component_policy_version": self.component_policy_version,
                "scores": [
                    {
                        "passage_id": item.passage_id,
                        "score": item.rerank_score,
                        "raw_score": item.metadata.get(
                            "raw_rerank_score", item.rerank_score
                        ),
                        "component_context": item.metadata.get("component_context"),
                        "component_contexts": item.metadata.get("component_contexts", []),
                        "requested_component_context": item.metadata.get(
                            "requested_component_context"
                        ),
                        "compatible_component_contexts": item.metadata.get(
                            "compatible_component_contexts", []
                        ),
                        "component_match_kind": item.metadata.get(
                            "component_match_kind"
                        ),
                        "component_context_multiplier": item.metadata.get(
                            "component_context_multiplier", 1.0
                        ),
                        "evidence_role": item.metadata.get("evidence_role", "background"),
                        "claim_context_hint": item.metadata.get(
                            "claim_context_hint", "background"
                        ),
                        "section_quality_weight": item.metadata.get(
                            "section_quality_weight", 1.0
                        ),
                        "evidence_quality_multiplier": item.metadata.get(
                            "evidence_quality_multiplier", 1.0
                        ),
                    }
                    for item in ranked
                    if item.rerank_score is not None
                ],
            },
        )

    async def _api_rerank(
        self,
        query: str,
        candidates: list[SearchCandidate],
    ) -> list[SearchCandidate]:
        endpoint = self.settings.reranker_endpoint
        if endpoint is None:
            raise RagError(ErrorCode.RERANK_DEGRADED, "reranker endpoint is not configured")
        headers = {"Content-Type": "application/json"}
        if self.settings.reranker_api_key:
            headers["Authorization"] = f"Bearer {self.settings.reranker_api_key.get_secret_value()}"
        request = {
            "model": self.settings.reranker_model,
            "query": query,
            "documents": [self._structured_document(candidate) for candidate in candidates],
            "top_n": len(candidates),
            # qwen3-rerank supports this top-level field. The default is the
            # same QA-oriented instruction, but sending it explicitly makes
            # the intended ranking task auditable.
            "instruct": (
                "Given a web search query, retrieve relevant passages "
                "that answer the query."
            ),
        }
        last_error: Exception | None = None
        for attempt in range(1, self.settings.reranker_retries + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.settings.reranker_timeout_seconds,
                    trust_env=False,
                ) as client:
                    response = await client.post(endpoint, headers=headers, json=request)
                response.raise_for_status()
                payload = response.json()
                return self._parse_response(payload, candidates)
            except httpx.HTTPStatusError as exc:
                body = exc.response.text.replace("\n", " ")[:1200]
                last_error = RuntimeError(
                    f"HTTP {exc.response.status_code} from reranker: {body}"
                )
            except httpx.RequestError as exc:
                last_error = RuntimeError(
                    f"{type(exc).__name__} while connecting to reranker: {exc}"
                )
            except (ValueError, KeyError, TypeError) as exc:
                last_error = RuntimeError(
                    f"invalid reranker response ({type(exc).__name__}): {exc}"
                )
            if attempt < self.settings.reranker_retries:
                await asyncio.sleep(min(2 ** (attempt - 1), 4))
        detail = (
            f"{type(last_error).__name__}: {last_error}"
            if last_error is not None
            else "unknown error"
        )
        raise RagError(
            ErrorCode.RERANK_DEGRADED,
            f"reranker API failed after {self.settings.reranker_retries} attempts: {detail}",
            retryable=isinstance(last_error, RuntimeError),
        ) from last_error

    @staticmethod
    def _rerank_metadata(candidate: SearchCandidate) -> dict[str, Any]:
        metadata = candidate.metadata
        context_text = PassageReranker._candidate_context_text(candidate)
        contexts = classify_component_contexts(context_text)
        return {
            "section_title": candidate.section_title,
            "retrieval_sources": candidate.retrieval_sources,
            "graph_score": candidate.graph_score,
            "matched_entities": metadata.get("matched_entities"),
            "matched_entity_names": metadata.get("matched_entity_names"),
            "predicate": metadata.get("predicate"),
            "paradigm": metadata.get("paradigm"),
            "time_window": metadata.get("time_window"),
            "electrode_or_roi": metadata.get("electrode_or_roi"),
            "aspect_hits": metadata.get("aspect_hits", []),
            "aspect_coverage": metadata.get("aspect_coverage", 0.0),
            "query_variant_hit_count": metadata.get("query_variant_hit_count", 0),
            "evidence_role": metadata.get(
                "evidence_role",
                classify_evidence_role(candidate.text, candidate.section_title).value,
            ),
            "claim_context_hint": metadata.get(
                "claim_context_hint",
                infer_claim_context(candidate.section_title, candidate.text),
            ),
            "section_quality_weight": metadata.get(
                "section_quality_weight",
                section_quality_weight(candidate.section_title, candidate.text),
            ),
            "component_context": (
                contexts[0].value if contexts else ComponentContext.UNKNOWN.value
            ),
            "component_contexts": [context.value for context in contexts],
        }

    @staticmethod
    def _candidate_context_text(candidate: SearchCandidate) -> str:
        graph_assertion = candidate.metadata.get("graph_assertion")
        graph_text = (
            json.dumps(graph_assertion, ensure_ascii=False, sort_keys=True)
            if isinstance(graph_assertion, dict)
            else str(graph_assertion or "")
        )
        return " ".join(
            value
            for value in (
                candidate.section_title or "",
                candidate.text,
                graph_text,
            )
            if value
        )

    @classmethod
    def _structured_document(cls, candidate: SearchCandidate) -> str:
        """Expose graph/query evidence fields to the reranker without rewriting text."""

        metadata = cls._rerank_metadata(candidate)
        lines = [
            f"Section: {candidate.section_title or ''}",
            f"Retrieval channels: {', '.join(candidate.retrieval_sources)}",
            f"Candidate component context: {metadata['component_context']}",
            f"Candidate component contexts: {', '.join(metadata['component_contexts'])}",
            f"Requested aspect hits: {', '.join(str(x) for x in metadata['aspect_hits'])}",
            f"Evidence role: {metadata['evidence_role']}",
            f"Claim context: {metadata['claim_context_hint']}",
            f"Section quality: {metadata['section_quality_weight']}",
            f"Paradigm: {metadata['paradigm'] or ''}",
            f"Time window: {metadata['time_window'] or ''}",
            f"Electrode/ROI: {metadata['electrode_or_roi'] or ''}",
            f"Predicate: {metadata['predicate'] or ''}",
            f"Graph score: {candidate.graph_score:.6f}",
            "Passage:",
            candidate.text,
        ]
        return "\n".join(lines)

    @staticmethod
    def _parse_response(payload: Any, candidates: list[SearchCandidate]) -> list[SearchCandidate]:
        if not isinstance(payload, dict):
            raise ValueError("invalid reranker response")
        results = payload.get("results")
        if results is None and isinstance(payload.get("output"), dict):
            results = payload["output"].get("results")
        if not isinstance(results, list):
            raise ValueError("reranker results missing")
        ranked: list[SearchCandidate] = []
        used: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            index = int(item.get("index", -1))
            if index < 0 or index >= len(candidates) or index in used:
                continue
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            candidate = candidates[index].model_copy(deep=True)
            candidate.rerank_score = score
            ranked.append(candidate)
            used.add(index)
        for index, candidate in enumerate(candidates):
            if index not in used:
                fallback = candidate.model_copy(deep=True)
                fallback.rerank_score = fallback.rrf_score
                ranked.append(fallback)
        return sorted(
            ranked,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -item.rrf_score,
                item.passage_id,
            ),
        )

    def _apply_component_context_policy(
        self,
        query: str,
        candidates: list[SearchCandidate],
    ) -> list[SearchCandidate]:
        """Apply deterministic subtype correction after any reranker backend."""

        if not self.settings.component_context_constraints_enabled:
            return candidates
        intent = infer_component_intent(query)
        if intent.preferred is None:
            return candidates

        adjusted: list[SearchCandidate] = []
        for candidate in candidates:
            item = candidate.model_copy(deep=True)
            actual_contexts = classify_component_contexts(
                self._candidate_context_text(candidate)
            )
            match_kind = component_match_kind(intent, actual_contexts)
            if match_kind is ComponentMatchKind.EXACT:
                multiplier = self.settings.component_context_match_boost
            elif match_kind is ComponentMatchKind.COMPATIBLE:
                multiplier = self.settings.component_context_generic_weight
            elif match_kind is ComponentMatchKind.MISMATCH:
                multiplier = (
                    self.settings.component_context_strict_mismatch_weight
                    if intent.strict
                    else self.settings.component_context_soft_mismatch_weight
                )
            else:
                multiplier = 1.0

            primary = (
                actual_contexts[0] if actual_contexts else ComponentContext.UNKNOWN
            )
            raw_score = float(item.rerank_score or 0.0)
            item.rerank_score = raw_score * multiplier
            item.metadata = {
                **item.metadata,
                "raw_rerank_score": raw_score,
                "component_context": primary.value,
                "component_contexts": [
                    context.value for context in actual_contexts
                ],
                "requested_component_context": intent.preferred.value,
                "compatible_component_contexts": [
                    context.value for context in intent.compatible
                ],
                "component_match_kind": match_kind.value,
                "component_context_multiplier": multiplier,
                "component_policy_version": self.component_policy_version,
            }
            adjusted.append(item)

        return sorted(
            adjusted,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -item.rrf_score,
                item.passage_id,
            ),
        )

    def _apply_evidence_quality_policy(
        self,
        candidates: list[SearchCandidate],
    ) -> list[SearchCandidate]:
        """Downweight hypotheses/methods while preserving limitation and contradiction evidence."""

        role_weights = {
            "support": 1.0,
            "limitation": 0.98,
            "contradiction": 0.98,
            "background": 0.78,
        }
        adjusted: list[SearchCandidate] = []
        for candidate in candidates:
            item = candidate.model_copy(deep=True)
            role = classify_evidence_role(item.text, item.section_title)
            context = infer_claim_context(item.section_title, item.text)
            section_weight = section_quality_weight(item.section_title, item.text)
            multiplier = role_weights[role.value] * section_weight
            raw_score = float(item.rerank_score or 0.0)
            item.rerank_score = raw_score * multiplier
            item.metadata = {
                **item.metadata,
                "pre_evidence_quality_score": raw_score,
                "evidence_role": role.value,
                "claim_context_hint": context,
                "section_quality_weight": section_weight,
                "evidence_quality_multiplier": multiplier,
            }
            adjusted.append(item)
        return sorted(
            adjusted,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -item.rrf_score,
                item.passage_id,
            ),
        )

    def _rule_rerank(
        self,
        query: str,
        candidates: list[SearchCandidate],
        route: QueryRoute,
        run_context: RunAnalysisContext | None,
    ) -> list[SearchCandidate]:
        query_terms = self._lexical_terms(query)
        context_terms: set[str] = set()
        if run_context:
            context_values = [
                run_context.paradigm,
                *run_context.conditions,
                *run_context.electrodes_or_rois,
                *run_context.time_windows,
            ]
            for value in context_values:
                if value:
                    context_terms.update(self._lexical_terms(value))
        ranked: list[SearchCandidate] = []
        for candidate in candidates:
            folded = candidate.text.casefold()
            passage_terms = self._lexical_terms(candidate.text)
            matched_query_terms = sorted(query_terms & passage_terms)
            lexical = len(matched_query_terms) / max(1, len(query_terms))
            condition = (
                sum(1 for term in context_terms if term in folded)
                / max(1, len(context_terms))
                if context_terms
                else 0.0
            )
            exact_tool = 0.0
            if route is QueryRoute.TOOL_DOCUMENTATION:
                tool_terms = [
                    term
                    for term in query_terms
                    if term.startswith("pop_") or "eeg" in term
                ]
                exact_tool = 0.25 if any(term in folded for term in tool_terms) else 0.0
            candidate_copy = candidate.model_copy(deep=True)
            candidate_copy.metadata = {
                **candidate_copy.metadata,
                "rule_lexical_score": lexical,
                "rule_matched_query_terms": matched_query_terms,
            }
            candidate_copy.rerank_score = (
                candidate.rrf_score * 10.0
                + candidate.graph_score * 0.2
                + lexical
                + condition * 0.35
                + exact_tool
            )
            ranked.append(candidate_copy)
        return sorted(
            ranked,
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else -1.0),
                -item.rrf_score,
                item.passage_id,
            ),
        )

    @staticmethod
    def _lexical_terms(text: str) -> set[str]:
        """Return lightweight multilingual terms for deterministic fallback ranking.

        The production reranker is preferred. This tokenizer only needs to provide a
        conservative overlap signal when that model is unavailable. A tiny English
        stemmer lets ``filter``, ``filtered`` and ``filtering`` match each other while
        preserving CJK chunks produced by the existing Unicode regex.
        """

        terms: set[str] = set()
        for raw in re.findall(r"[\w-]+", text.casefold()):
            if len(raw) <= 1:
                continue
            term = raw
            if re.fullmatch(r"[a-z][a-z0-9_-]*", term):
                for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
                    if term.endswith(suffix) and len(term) - len(suffix) >= 4:
                        term = term[: -len(suffix)]
                        break
            terms.add(term)
        return terms
