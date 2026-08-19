"""Concrete LlamaIndex Workflow classes used by the EEG RAG runtime.

These classes live at module scope so LlamaIndex can inspect and register
``@step`` methods as real bound workflow methods.  Defining step functions
inside another function and attaching them later with ``type(...)`` is not
portable across LlamaIndex Workflow versions because decoration and signature
validation happen before the dynamic class exists.
"""

from collections.abc import Callable
from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step

from rag.models import ErrorCode, RagError


class EvidenceReadyEvent(Event):
    query: str
    bundle: Any


class SynthesisReadyEvent(Event):
    query: str
    bundle: Any
    answer_text: str


class EEGAnswerWorkflow(Workflow):
    """Coordinate retrieval, synthesis, and citation verification."""

    def __init__(
        self,
        *,
        adapter: Any,
        query_engine: Any,
        extractive_fallback: Callable[..., Any],
        verified_answer: Callable[..., Any],
        operation_id: str,
        started: float,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout, verbose=False)
        self._adapter = adapter
        self._query_engine = query_engine
        self._extractive_fallback = extractive_fallback
        self._verified_answer = verified_answer
        self._operation_id = operation_id
        self._started = started

    @step
    async def retrieve(self, ev: StartEvent) -> EvidenceReadyEvent | StopEvent:
        raw_query = str(ev.get("query") or "").strip()
        if not raw_query:
            raise RagError(ErrorCode.CONTEXT_INVALID, "query must not be empty")

        await self._adapter.aretrieve(QueryBundle(query_str=raw_query))
        bundle = self._adapter.last_bundle
        if bundle is None:
            raise RagError(ErrorCode.NO_EVIDENCE, "retriever returned no EvidenceBundle")
        if not bundle.passages:
            return StopEvent(
                result=self._extractive_fallback(
                    raw_query,
                    bundle,
                    operation_id=self._operation_id,
                    started=self._started,
                    warning="RAG_SYNTHESIS_SKIPPED_NO_EVIDENCE",
                )
            )
        return EvidenceReadyEvent(query=raw_query, bundle=bundle)

    @step
    async def synthesize(self, ev: EvidenceReadyEvent) -> SynthesisReadyEvent:
        response = await self._query_engine.aquery(ev.query)
        return SynthesisReadyEvent(
            query=ev.query,
            bundle=ev.bundle,
            answer_text=str(response).strip(),
        )

    @step
    async def verify(self, ev: SynthesisReadyEvent) -> StopEvent:
        answer = self._verified_answer(
            ev.query,
            ev.answer_text,
            ev.bundle,
            operation_id=self._operation_id,
            started=self._started,
        )
        answer.timings["answer_workflow_standard_components"] = 1.0
        return StopEvent(result=answer)


class PreparedQueryEvent(Event):
    query: str
    normalized_query: str
    route: str


class RetrievalCompleteEvent(Event):
    outcome: Any


class EEGGraphRAGWorkflow(Workflow):
    """Coordinate normalized retrieval through a standard BaseRetriever."""

    def __init__(
        self,
        *,
        owner: Any,
        retriever: Any,
        adapter: Any,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout, verbose=False)
        self._owner = owner
        self._retriever = retriever
        self._adapter = adapter

    @step
    async def prepare(self, ev: StartEvent) -> PreparedQueryEvent:
        raw_query = str(ev.get("query") or "")
        normalized = self._retriever.normalize_query(raw_query)
        route = self._retriever.route_query(normalized)
        return PreparedQueryEvent(
            query=raw_query,
            normalized_query=normalized,
            route=route.value,
        )

    @step
    async def retrieve(self, ev: PreparedQueryEvent) -> RetrievalCompleteEvent:
        await self._adapter.aretrieve(QueryBundle(query_str=ev.query))
        if self._adapter.last_outcome is None:
            raise RagError(ErrorCode.NO_EVIDENCE, "BaseRetriever returned no outcome")
        return RetrievalCompleteEvent(outcome=self._adapter.last_outcome)

    @step
    async def complete(self, ev: RetrievalCompleteEvent) -> StopEvent:
        ev.outcome.framework_info = self._owner.framework_info()
        ev.outcome.timings = {
            **ev.outcome.timings,
            "workflow_standard_retriever": 1.0,
        }
        return StopEvent(result=ev.outcome)
