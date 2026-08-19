"""Standard LlamaIndex query components for the EEG evidence pipeline.

The authoritative retrieval logic remains in :class:`rag.service.RagService` and
its SQLite/Qdrant stores. This module adapts that validated evidence contract to
LlamaIndex's standard Workflow -> BaseRetriever -> RetrieverQueryEngine ->
ResponseSynthesizer interfaces without relaxing EEG-domain gates, role
constraints, relevance thresholds, or citation verification.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from rag.agent_settings_compat import load_agent_settings
from rag.config import RagSettings
from rag.llamaindex.compat import (
    classify_llamaindex_error,
    probe_query_engine_api,
)
from rag.models import (
    AnswerClaim,
    Citation,
    CitationAnswer,
    ErrorCode,
    EvidenceBundle,
    QueryRoute,
    RagError,
)

RetrieveCallback = Callable[[str], Awaitable[EvidenceBundle]]

_CITATION_RE = re.compile(r"\[(C\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+|\n+")


class LlamaIndexQueryRuntime:
    """Run the complete standard LlamaIndex answer chain lazily.

    A standard ``BaseRetriever`` exposes the existing domain-constrained
    ``EvidenceBundle`` retrieval API. A ``RetrieverQueryEngine`` invokes a
    citation-aware ``ResponseSynthesizer``. A Workflow explicitly coordinates
    retrieval, no-evidence short-circuiting, synthesis, and final citation
    verification.
    """

    def __init__(self, rag_settings: RagSettings) -> None:
        self.rag_settings = rag_settings
        self.agent_settings = load_agent_settings()

    @property
    def available(self) -> bool:
        return probe_query_engine_api().available

    async def answer(
        self,
        query: str,
        retrieve_callback: RetrieveCallback,
        *,
        operation_id: str,
    ) -> CitationAnswer:
        started = time.perf_counter()
        capability = probe_query_engine_api()
        if not capability.available:
            return await self._unavailable_or_fallback(
                query,
                retrieve_callback,
                operation_id=operation_id,
                started=started,
                warning=ErrorCode.LLAMAINDEX_UNAVAILABLE.value,
                message=capability.detail,
            )

        if not self.rag_settings.llamaindex_query_engine_enabled:
            bundle = await retrieve_callback(query)
            return self._extractive_fallback(
                query,
                bundle,
                operation_id=operation_id,
                started=started,
                warning="RAG_QUERY_ENGINE_DISABLED",
            )
        if not self.rag_settings.llamaindex_response_synthesis_enabled:
            bundle = await retrieve_callback(query)
            return self._extractive_fallback(
                query,
                bundle,
                operation_id=operation_id,
                started=started,
                warning="RAG_RESPONSE_SYNTHESIS_DISABLED",
            )

        try:
            adapter = self._build_retriever(retrieve_callback)
            query_engine = self._build_query_engine(adapter)
            return await self._run_workflow(
                query,
                adapter,
                query_engine,
                operation_id=operation_id,
                started=started,
            )
        except Exception as exc:
            error = classify_llamaindex_error(
                exc,
                default=ErrorCode.LLAMAINDEX_QUERY_ENGINE_FAILED,
                context="LlamaIndex QueryEngine answer failed",
            )
            if self.rag_settings.llamaindex_required:
                raise error from exc
            adapter_bundle = getattr(locals().get("adapter"), "last_bundle", None)
            bundle = adapter_bundle or await retrieve_callback(query)
            return self._extractive_fallback(
                query,
                bundle,
                operation_id=operation_id,
                started=started,
                warning=error.code,
            )

    async def _unavailable_or_fallback(
        self,
        query: str,
        callback: RetrieveCallback,
        *,
        operation_id: str,
        started: float,
        warning: str,
        message: str,
    ) -> CitationAnswer:
        if self.rag_settings.llamaindex_required:
            raise RagError(ErrorCode.DEPENDENCY_MISSING, message)
        bundle = await callback(query)
        return self._extractive_fallback(
            query,
            bundle,
            operation_id=operation_id,
            started=started,
            warning=warning,
        )

    async def _run_workflow(
        self,
        query: str,
        adapter: Any,
        query_engine: Any,
        *,
        operation_id: str,
        started: float,
    ) -> CitationAnswer:
        """Coordinate standard Retriever and QueryEngine components with Workflow."""

        from rag.llamaindex.workflows_runtime import EEGAnswerWorkflow

        workflow = EEGAnswerWorkflow(
            adapter=adapter,
            query_engine=query_engine,
            extractive_fallback=self._extractive_fallback,
            verified_answer=self._verified_answer,
            operation_id=operation_id,
            started=started,
            timeout=self.rag_settings.llamaindex_workflow_timeout_seconds,
        )
        result = await workflow.run(query=query)
        if not isinstance(result, CitationAnswer):
            raise RagError(ErrorCode.NO_EVIDENCE, "answer Workflow returned an invalid result")
        return result

    def _build_retriever(self, callback: RetrieveCallback) -> Any:
        from llama_index.core import QueryBundle
        from llama_index.core.retrievers import BaseRetriever
        from llama_index.core.schema import NodeWithScore, TextNode

        max_context_chars = self.rag_settings.llamaindex_answer_max_context_chars

        class EEGEvidenceRetriever(BaseRetriever):
            """Standard BaseRetriever backed by the validated EvidenceBundle API."""

            def __init__(self) -> None:
                super().__init__()
                self.last_bundle: EvidenceBundle | None = None
                self.last_query: str | None = None
                self.last_nodes: list[NodeWithScore] = []

            async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                query_str = query_bundle.query_str
                if self.last_bundle is not None and self.last_query == query_str:
                    return list(self.last_nodes)
                bundle = await callback(query_str)
                nodes = _bundle_nodes(bundle, TextNode, NodeWithScore, max_context_chars)
                self.last_query = query_str
                self.last_bundle = bundle
                self.last_nodes = nodes
                return list(nodes)

            def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    return asyncio.run(self._aretrieve(query_bundle))
                raise RuntimeError("Use aretrieve/aquery inside an active event loop")

        return EEGEvidenceRetriever()

    def _build_query_engine(self, retriever: Any) -> Any:
        from llama_index.core import PromptTemplate, get_response_synthesizer
        from llama_index.core.query_engine import RetrieverQueryEngine

        llm = self._build_openai_compatible_llm()
        prompt = PromptTemplate(
            """
你是 EEG/ERP 文献证据回答器。只能依据“证据上下文”作答，不得使用上下文之外的事实。

规则：
1. 每个可核验的事实句末必须标注一个或多个证据编号，例如 [C1] 或 [C1][C2]。
2. 不得编造时间窗、电极、参数、统计结论、菜单路径或推荐值。
3. 证据不足时明确写“现有证据不足”，不要用常识补全。
4. 区分论文中的观察结果、工具文档中的操作说明以及一般背景描述。
5. 问题为中文时用中文回答；问题为英文时用英文回答。
6. 不要输出参考文献列表，系统会根据编号生成引用对象。

证据上下文：
---------------------
{context_str}
---------------------
问题：{query_str}
答案：
""".strip()
        )
        synthesizer = get_response_synthesizer(
            llm=llm,
            response_mode=self.rag_settings.llamaindex_response_mode,
            text_qa_template=prompt,
        )
        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=synthesizer,
        )

    def _build_openai_compatible_llm(self) -> Any:
        from llama_index.core.llms import (
            CompletionResponse,
            CompletionResponseGen,
            CustomLLM,
            LLMMetadata,
        )
        from llama_index.core.llms.callbacks import llm_completion_callback

        settings = self.agent_settings
        if settings.model_provider != "openai_compatible":
            raise RagError(
                ErrorCode.CONFIG_MISSING,
                "EEG_AGENT_MODEL_PROVIDER must be openai_compatible for answer synthesis",
            )
        endpoint = f"{settings.model_base_url.rstrip('/')}/chat/completions"
        api_key = settings.model_api_key.get_secret_value() if settings.model_api_key else None
        timeout = settings.model_timeout_seconds
        retries = settings.model_retries
        configured_model_name = settings.model_name
        configured_context_window = self.rag_settings.llamaindex_answer_context_window
        configured_max_tokens = self.rag_settings.llamaindex_answer_max_tokens

        class OpenAICompatibleLlamaLLM(CustomLLM):
            context_window: int = configured_context_window
            num_output: int = configured_max_tokens
            model_name: str = configured_model_name

            @property
            def metadata(self) -> LLMMetadata:
                return LLMMetadata(
                    context_window=self.context_window,
                    num_output=self.num_output,
                    model_name=self.model_name,
                    is_chat_model=True,
                )

            @llm_completion_callback()
            def complete(
                self,
                prompt: str,
                formatted: bool = False,
                **kwargs: Any,
            ) -> CompletionResponse:
                del formatted, kwargs
                with httpx.Client(timeout=timeout, trust_env=False) as client:
                    text = _completion_request(
                        client,
                        endpoint,
                        api_key,
                        self.model_name,
                        prompt,
                        self.num_output,
                        retries,
                    )
                return CompletionResponse(text=text)

            async def acomplete(
                self,
                prompt: str,
                formatted: bool = False,
                **kwargs: Any,
            ) -> CompletionResponse:
                del formatted, kwargs
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                    text = await _acompletion_request(
                        client,
                        endpoint,
                        api_key,
                        self.model_name,
                        prompt,
                        self.num_output,
                        retries,
                    )
                return CompletionResponse(text=text)

            @llm_completion_callback()
            def stream_complete(
                self,
                prompt: str,
                formatted: bool = False,
                **kwargs: Any,
            ) -> CompletionResponseGen:
                response = self.complete(prompt, formatted=formatted, **kwargs)
                yield CompletionResponse(text=response.text, delta=response.text)

            async def astream_complete(
                self,
                prompt: str,
                formatted: bool = False,
                **kwargs: Any,
            ) -> Any:
                response = await self.acomplete(prompt, formatted=formatted, **kwargs)
                yield CompletionResponse(text=response.text, delta=response.text)

        return OpenAICompatibleLlamaLLM()

    def _verified_answer(
        self,
        query: str,
        answer: str,
        bundle: EvidenceBundle,
        *,
        operation_id: str,
        started: float,
    ) -> CitationAnswer:
        citation_by_ref = _citation_by_ref(bundle)
        claims: list[AnswerClaim] = []
        unsupported_refs: set[str] = set()
        factual_claims = 0
        supported_claims = 0

        for fragment in _claim_fragments(answer):
            refs = list(dict.fromkeys(_CITATION_RE.findall(fragment)))
            valid_ids: list[str] = []
            for ref in refs:
                citation = citation_by_ref.get(ref)
                if citation is None:
                    unsupported_refs.add(ref)
                    continue
                valid_ids.append(citation.citation_id)
            clean = _CITATION_RE.sub("", fragment).strip()
            if not clean:
                continue
            is_nonclaim = any(
                marker in clean.casefold()
                for marker in ("证据不足", "insufficient evidence", "无法确定", "cannot determine")
            )
            if not is_nonclaim:
                factual_claims += 1
                if valid_ids:
                    supported_claims += 1
            if valid_ids and len(valid_ids) == len(refs):
                support = "direct"
            elif valid_ids:
                support = "partial"
            else:
                support = "unsupported"
            claims.append(AnswerClaim(text=clean, citation_ids=valid_ids, support=support))

        coverage = supported_claims / factual_claims if factual_claims else 1.0
        warnings = list(bundle.warnings)
        if unsupported_refs:
            warnings.append("RAG_SYNTHESIS_UNKNOWN_CITATION")
        if self.rag_settings.llamaindex_require_citations and coverage < (
            self.rag_settings.llamaindex_min_citation_coverage
        ):
            warnings.append("RAG_SYNTHESIS_CITATION_COVERAGE_LOW")

        blocking = {
            ErrorCode.OUT_OF_DOMAIN.value,
            ErrorCode.LOW_RELEVANCE.value,
            ErrorCode.NO_EVIDENCE.value,
        }
        if not bundle.passages or blocking.intersection(bundle.warnings):
            status = "not_ready"
        elif "RAG_SYNTHESIS_CITATION_COVERAGE_LOW" in warnings:
            status = "degraded"
        elif bundle.degraded_components:
            status = "degraded"
        else:
            status = "ready"

        used_ids = {item for claim in claims for item in claim.citation_ids}
        citations = [item for item in bundle.citations if item.citation_id in used_ids]
        if not citations and bundle.passages:
            citations = bundle.citations
        sanitized_answer = _sanitize_unknown_citations(answer, citation_by_ref)
        return CitationAnswer(
            operation_id=operation_id,
            query=query,
            answer=sanitized_answer,
            status=status,
            route=bundle.route,
            claims=claims,
            citations=citations,
            evidence=bundle,
            citation_coverage=coverage,
            synthesis_model=self.agent_settings.model_name,
            warnings=list(dict.fromkeys(warnings)),
            degraded_components=list(bundle.degraded_components),
            timings={
                **bundle.timings,
                "answer_total_seconds": time.perf_counter() - started,
            },
        )

    def _extractive_fallback(
        self,
        query: str,
        bundle: EvidenceBundle,
        *,
        operation_id: str,
        started: float,
        warning: str,
    ) -> CitationAnswer:
        citation_by_passage = {item.passage_id: item for item in bundle.citations}
        citation_ref_by_passage = {
            item.passage_id: f"C{index}" for index, item in enumerate(bundle.citations, start=1)
        }
        if not bundle.passages:
            answer = (
                "该问题不在 EEG 知识域内。"
                if bundle.route is QueryRoute.OUT_OF_DOMAIN
                else "现有证据不足，无法生成可靠回答。"
            )
            claims: list[AnswerClaim] = []
        else:
            lines: list[str] = []
            claims = []
            for passage in bundle.passages:
                excerpt = " ".join(passage.text.split())[:500]
                citation = citation_by_passage.get(passage.passage_id)
                ref = citation_ref_by_passage.get(passage.passage_id)
                suffix = f" [{ref}]" if ref else ""
                lines.append(f"- {excerpt}{suffix}")
                citation_ids = [citation.citation_id] if citation else []
                claims.append(
                    AnswerClaim(
                        text=excerpt,
                        citation_ids=citation_ids,
                        support="direct" if citation_ids else "unsupported",
                    )
                )
            answer = "模型回答合成不可用，返回经过检索和门禁的证据摘录：\n" + "\n".join(lines)
        warnings = list(dict.fromkeys([*bundle.warnings, warning]))
        return CitationAnswer(
            operation_id=operation_id,
            query=query,
            answer=answer,
            status="degraded" if bundle.passages else "not_ready",
            route=bundle.route,
            claims=claims,
            citations=bundle.citations,
            evidence=bundle,
            citation_coverage=1.0 if claims and all(item.citation_ids for item in claims) else 0.0,
            synthesis_model=None,
            warnings=warnings,
            degraded_components=list(dict.fromkeys([*bundle.degraded_components, "synthesizer"])),
            timings={
                **bundle.timings,
                "answer_total_seconds": time.perf_counter() - started,
            },
        )


def _citation_by_ref(bundle: EvidenceBundle) -> dict[str, Citation]:
    return {f"C{index}": item for index, item in enumerate(bundle.citations, start=1)}


def _bundle_nodes(bundle: EvidenceBundle, text_node: Any, node_with_score: Any, limit: int) -> list[Any]:
    nodes: list[Any] = []
    remaining = limit
    citations_by_passage = {item.passage_id: item for item in bundle.citations}
    citation_ref_by_passage = {
        item.passage_id: f"C{index}" for index, item in enumerate(bundle.citations, start=1)
    }
    for passage in bundle.passages:
        if remaining <= 0:
            break
        citation = citations_by_passage.get(passage.passage_id)
        ref = citation_ref_by_passage.get(passage.passage_id)
        if citation is None or ref is None:
            # The synthesizer only receives nodes with a verified Citation object.
            continue
        text = passage.text[:remaining]
        remaining -= len(text)
        content = (
            f"[{ref}] source={citation.title}; section={passage.section_title or ''}; "
            f"locator={citation.locator}\n{text}"
        )
        node = text_node(
            id_=passage.passage_id,
            text=content,
            metadata={
                "citation_ref": ref,
                "citation_id": citation.citation_id,
                "passage_id": passage.passage_id,
                "source_id": passage.source_id,
                "route": bundle.route.value,
                "retrieval_sources": passage.retrieval_sources,
            },
            excluded_llm_metadata_keys=["retrieval_sources"],
        )
        score = passage.rerank_score if passage.rerank_score is not None else passage.fusion_score
        nodes.append(node_with_score(node=node, score=score))
    return nodes


def _claim_fragments(answer: str) -> list[str]:
    return [item.strip(" -\t") for item in _SENTENCE_RE.split(answer) if item.strip(" -\t")]


def _sanitize_unknown_citations(answer: str, valid: dict[str, Citation]) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group(0) if match.group(1) in valid else ""

    return _CITATION_RE.sub(replace, answer).strip()


def _headers(api_key: str | None) -> dict[str, str]:
    result = {"Content-Type": "application/json"}
    if api_key:
        result["Authorization"] = f"Bearer {api_key}"
    return result


def _extract_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise TypeError("completion response must be an object")
    content = payload["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise TypeError("completion content must be text")
    return content.strip()


def _completion_request(
    client: httpx.Client,
    endpoint: str,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    retries: int,
) -> str:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = client.post(
                endpoint,
                headers=_headers(api_key),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            return _extract_text(response.json())
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(0.25 * (attempt + 1))
    raise RuntimeError("answer model request failed after retries") from last_error


async def _acompletion_request(
    client: httpx.AsyncClient,
    endpoint: str,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    retries: int,
) -> str:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = await client.post(
                endpoint,
                headers=_headers(api_key),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            return _extract_text(response.json())
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                await asyncio.sleep(0.25 * (attempt + 1))
    raise RuntimeError("answer model request failed after retries") from last_error
