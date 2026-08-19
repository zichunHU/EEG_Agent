"""Runtime capability probes and safe helpers for optional LlamaIndex APIs.

The project intentionally imports LlamaIndex lazily.  Distribution metadata alone
is not a sufficient health check because the namespace package can be present
while a required Workflow, PropertyGraph, retriever, or LLM API is missing or
incompatible.  These probes validate the exact public APIs used by this project.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rag.models import ErrorCode, RagError


@dataclass(frozen=True, slots=True)
class LlamaIndexCapability:
    """Result of importing one coherent LlamaIndex capability set."""

    name: str
    available: bool
    version: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def detail(self) -> str:
        if self.available:
            return f"{self.name}=available; version={self.version or 'unknown'}"
        suffix = ": ".join(
            value for value in (self.error_type, self.error_message) if value
        )
        return f"{self.name}=unavailable" + (f"; {suffix}" if suffix else "")


def llamaindex_version() -> str | None:
    """Return the installed core distribution version without using module attributes."""

    try:
        return importlib.metadata.version("llama-index-core")
    except importlib.metadata.PackageNotFoundError:
        return None


def _safe_error_message(exc: BaseException, *, limit: int = 240) -> str:
    text = " ".join(str(exc).split())
    if len(text) > limit:
        return f"{text[: limit - 3]}..."
    return text


def _probe(name: str, importer: Callable[[], None]) -> LlamaIndexCapability:
    version = llamaindex_version()
    try:
        importer()
    except Exception as exc:  # capability probes must never crash doctor/status
        return LlamaIndexCapability(
            name=name,
            available=False,
            version=version,
            error_type=type(exc).__name__,
            error_message=_safe_error_message(exc),
        )
    return LlamaIndexCapability(name=name, available=True, version=version)


@lru_cache(maxsize=1)
def probe_workflow_api() -> LlamaIndexCapability:
    """Validate Workflow/Event/step and standard retrieval node APIs."""

    def importer() -> None:
        from llama_index.core import QueryBundle  # noqa: F401
        from llama_index.core.retrievers import BaseRetriever  # noqa: F401
        from llama_index.core.schema import NodeWithScore, TextNode  # noqa: F401
        from llama_index.core.workflow import (  # noqa: F401
            Event,
            StartEvent,
            StopEvent,
            Workflow,
            step,
        )
        from rag.llamaindex.workflows_runtime import (  # noqa: F401
            EEGAnswerWorkflow,
            EEGGraphRAGWorkflow,
        )

    return _probe("workflow_api", importer)


@lru_cache(maxsize=1)
def probe_property_graph_api() -> LlamaIndexCapability:
    """Validate every PropertyGraph API imported by the graph projection code."""

    def importer() -> None:
        from llama_index.core import PropertyGraphIndex  # noqa: F401
        from llama_index.core.graph_stores.types import (  # noqa: F401
            ChunkNode,
            EntityNode,
            Relation,
        )

        try:
            from llama_index.core.graph_stores import SimplePropertyGraphStore  # noqa: F401
        except ImportError:
            from llama_index.core.graph_stores.simple_labelled import (  # noqa: F401
                SimplePropertyGraphStore,
            )
        try:
            from llama_index.core.indices.property_graph.transformations import (  # noqa: F401
                ImplicitPathExtractor,
            )
        except ImportError:
            from llama_index.core.indices.property_graph.transformations.implicit import (
                ImplicitPathExtractor,
            )
        try:
            from llama_index.core.llms import MockLLM  # noqa: F401
        except ImportError:
            from llama_index.core.llms.mock import MockLLM  # noqa: F401

        from llama_index.core.ingestion import IngestionPipeline  # noqa: F401
        from llama_index.core.schema import TransformComponent  # noqa: F401
        from llama_index.core.storage.docstore import SimpleDocumentStore  # noqa: F401

    return _probe("property_graph_api", importer)


@lru_cache(maxsize=1)
def probe_query_engine_api() -> LlamaIndexCapability:
    """Validate the QueryEngine, synthesizer, prompt, and custom LLM APIs."""

    def importer() -> None:
        from llama_index.core import (  # noqa: F401
            PromptTemplate,
            QueryBundle,
            get_response_synthesizer,
        )
        from llama_index.core.llms import (  # noqa: F401
            CompletionResponse,
            CompletionResponseGen,
            CustomLLM,
            LLMMetadata,
        )
        from llama_index.core.llms.callbacks import llm_completion_callback  # noqa: F401
        from llama_index.core.query_engine import RetrieverQueryEngine  # noqa: F401
        from llama_index.core.retrievers import BaseRetriever  # noqa: F401
        from llama_index.core.schema import NodeWithScore, TextNode  # noqa: F401
        from llama_index.core.workflow import (  # noqa: F401
            Event,
            StartEvent,
            StopEvent,
            Workflow,
            step,
        )

    return _probe("query_engine_api", importer)


def clear_probe_caches() -> None:
    """Clear cached probes; primarily useful after dependency installation and in tests."""

    probe_workflow_api.cache_clear()
    probe_property_graph_api.cache_clear()
    probe_query_engine_api.cache_clear()


def typed_workflow_step(
    step_decorator: Callable[[Callable[..., Any]], Any],
    function: Callable[..., Any],
    *,
    event_type: type[Any],
    return_type: Any,
) -> Any:
    """Apply concrete event annotations before LlamaIndex inspects a local step.

    ``from __future__ import annotations`` stores annotations as strings.  Event
    classes created inside a method are not present in module globals, so a
    decorator that resolves type hints during class creation cannot resolve them.
    Assigning concrete class objects before applying ``@step`` avoids that failure
    while keeping optional LlamaIndex imports lazy.
    """

    annotations = dict(getattr(function, "__annotations__", {}))
    annotations["ev"] = event_type
    annotations["return"] = return_type
    function.__annotations__ = annotations
    return step_decorator(function)


def classify_llamaindex_error(
    exc: BaseException,
    *,
    default: ErrorCode,
    context: str,
) -> RagError:
    """Preserve dependency errors and classify runtime failures accurately."""

    if isinstance(exc, RagError):
        return exc
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return RagError(
            ErrorCode.DEPENDENCY_MISSING,
            f"{context}: {type(exc).__name__}: {_safe_error_message(exc)}",
            retryable=False,
        )
    return RagError(
        default,
        f"{context}: {type(exc).__name__}: {_safe_error_message(exc)}",
        retryable=True,
    )
