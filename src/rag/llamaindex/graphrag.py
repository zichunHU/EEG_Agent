"""LlamaIndex-backed, versioned EEG property graph and retrieval workflow.

LlamaIndex owns the PropertyGraphIndex projection and Workflow orchestration.
The project's SQLite/Qdrant repositories remain authoritative for versioning,
filters, citations, checkpoints, and rollback.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.assertion_sanity import is_invalid_assertion
from rag.component_context import (
    ComponentIntent,
    ComponentMatchKind,
    classify_component_contexts,
    component_match_kind,
)
from rag.config import RagSettings
from rag.llamaindex.compat import (
    classify_llamaindex_error,
    llamaindex_version,
    probe_property_graph_api,
    probe_workflow_api,
)
from rag.models import (
    AssertionBinding,
    AssertionRole,
    ComponentContext,
    Entity,
    ErrorCode,
    EvidenceAssertion,
    GraphFrameworkInfo,
    GraphPath,
    Passage,
    QueryGraphPlan,
    RagError,
    RetrievalFilters,
    SearchCandidate,
    SourceDocument,
    ValidationStatus,
)
from rag.repository import RagRepository, deduplicate_graph_paths, graph_path_semantic_key


@dataclass(slots=True)
class _BindingIndex:
    """Pre-indexed immutable assertion bindings for one graph version."""

    graph_version: str
    by_assertion: dict[str, tuple[AssertionBinding, ...]]
    degree_by_entity: dict[str, int]
    binding_count: int


@dataclass(slots=True)
class _GraphTraversalResult:
    """CPU-only graph traversal result hydrated from SQLite asynchronously."""

    paths: list[GraphPath]
    ranked_passage_ids: list[str]
    passage_scores: dict[str, float]
    best_assertion_by_passage: dict[str, dict[str, Any]]
    limited: bool


@dataclass(slots=True)
class _GraphCacheEntry:
    """TTL cache entry for a fully hydrated graph result."""

    expires_at: float
    value: tuple[list[GraphPath], list[SearchCandidate], bool]


class LlamaIndexGraphRAG:
    """Build, activate, load, and query a LlamaIndex PropertyGraphIndex."""

    backend_name = "SimplePropertyGraphStore"

    def __init__(self, settings: RagSettings, repository: RagRepository) -> None:
        self.settings = settings
        self.repository = repository
        self._loaded_version: str | None = None
        self._index: Any | None = None
        self._store: Any | None = None
        self._load_lock = threading.RLock()
        self._binding_index: _BindingIndex | None = None
        self._binding_lock = asyncio.Lock()
        self._result_cache: OrderedDict[str, _GraphCacheEntry] = OrderedDict()
        self._result_cache_lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return self.property_graph_available and self.workflow_available

    @property
    def property_graph_available(self) -> bool:
        return probe_property_graph_api().available

    @property
    def workflow_available(self) -> bool:
        return probe_workflow_api().available

    @property
    def framework_version(self) -> str | None:
        return llamaindex_version()

    def framework_info(self) -> GraphFrameworkInfo:
        return GraphFrameworkInfo(
            framework_version=self.framework_version,
            graph_schema_version=self.settings.llamaindex_graph_schema_version,
            property_graph_backend=self.backend_name,
            shadow_mode=self.settings.llamaindex_shadow_mode,
        )

    @staticmethod
    def _property_graph_imports() -> tuple[Any, Any, Any, Any, Any, Any]:
        """Import the supported LlamaIndex property-graph API lazily.

        LlamaIndex has kept the public classes stable while occasionally moving
        re-export locations. Supporting both canonical and re-export imports
        makes a persisted graph survive compatible patch upgrades.
        """

        from llama_index.core import PropertyGraphIndex

        try:
            from llama_index.core.graph_stores import SimplePropertyGraphStore
        except ImportError:  # pragma: no cover - compatibility with older patch releases
            from llama_index.core.graph_stores.simple_labelled import (
                SimplePropertyGraphStore,
            )
        from llama_index.core.graph_stores.types import ChunkNode, EntityNode, Relation

        try:
            from llama_index.core.indices.property_graph.transformations import (
                ImplicitPathExtractor,
            )
        except ImportError:  # pragma: no cover - defensive import compatibility
            from llama_index.core.indices.property_graph.transformations.implicit import (
                ImplicitPathExtractor,
            )
        try:
            from llama_index.core.llms import MockLLM
        except ImportError:  # pragma: no cover - defensive import compatibility
            from llama_index.core.llms.mock import MockLLM

        return (
            PropertyGraphIndex,
            SimplePropertyGraphStore,
            ChunkNode,
            EntityNode,
            Relation,
            (ImplicitPathExtractor, MockLLM),
        )

    def _validated_kg_transformer(
        self,
        entities: Sequence[Entity],
        assertions: Sequence[EvidenceAssertion],
        bindings: Sequence[AssertionBinding],
        graph_version: str,
    ) -> Any:
        """Create a standard LlamaIndex KG extractor from validated EEG records.

        Unlike a general-purpose LLM extractor, this ``TransformComponent`` only
        emits entities, EvidenceAssertion hyperedge nodes, and role-bearing
        relations that have already passed the project's grounding validators.
        It writes LlamaIndex's canonical ``KG_NODES_KEY``/``KG_RELATIONS_KEY``
        metadata, so ``PropertyGraphIndex`` performs the actual graph ingestion.
        """

        from llama_index.core.graph_stores.types import (
            EntityNode,
            KG_NODES_KEY,
            KG_RELATIONS_KEY,
            Relation,
        )
        from llama_index.core.schema import TransformComponent

        entity_payloads = {
            item.entity_id: item.model_dump(mode="json") for item in entities
        }
        entity_ids_by_passage: dict[str, set[str]] = defaultdict(set)
        for entity in entities:
            for mention in entity.source_mentions:
                entity_ids_by_passage[mention.passage_id].add(entity.entity_id)

        assertion_payloads_by_passage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        passage_by_assertion: dict[str, str] = {}
        blocking_warnings = {
            "TEMPORAL_IS_TIME_NOT_BRAIN_REGION",
            "LOCALIZATION_NOT_LITERAL",
            "COMPONENT_INTERPRETATION_REJECTED_BY_SOURCE",
        }
        for assertion in assertions:
            if (
                assertion.validation_status is not ValidationStatus.ACCEPTED
                or assertion.extraction_confidence
                < self.settings.llamaindex_assertion_min_confidence
                or assertion.negated
                or assertion.claim_context == "hypothesis"
                or blocking_warnings.intersection(assertion.validation_warnings)
                or is_invalid_assertion(assertion)
            ):
                continue
            assertion_payloads_by_passage[assertion.passage_id].append(
                assertion.model_dump(mode="json")
            )
            passage_by_assertion[assertion.assertion_id] = assertion.passage_id

        binding_payloads_by_assertion: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for binding in bindings:
            if binding.assertion_id in passage_by_assertion:
                binding_payloads_by_assertion[binding.assertion_id].append(
                    binding.model_dump(mode="json")
                )
                entity_ids_by_passage[passage_by_assertion[binding.assertion_id]].add(
                    binding.entity_id
                )

        class EEGValidatedKGExtractor(TransformComponent):
            entity_payloads: dict[str, dict[str, Any]]
            entity_ids_by_passage: dict[str, set[str]]
            assertion_payloads_by_passage: dict[str, list[dict[str, Any]]]
            binding_payloads_by_assertion: dict[str, list[dict[str, Any]]]
            graph_version: str

            @classmethod
            def class_name(cls) -> str:
                return "EEGValidatedKGExtractor"

            def __call__(self, nodes: list[Any], **kwargs: Any) -> list[Any]:
                del kwargs
                for node in nodes:
                    passage_id = str(
                        getattr(node, "node_id", None) or getattr(node, "id_", "")
                    )
                    kg_nodes: dict[str, Any] = {}
                    kg_relations: list[Any] = []
                    for entity_id in sorted(
                        self.entity_ids_by_passage.get(passage_id, set())
                    ):
                        payload = self.entity_payloads.get(entity_id)
                        if payload is None:
                            continue
                        kg_nodes[entity_id] = EntityNode(
                            name=entity_id,
                            label=str(payload["entity_type"]),
                            properties={
                                "entity_id": entity_id,
                                "canonical_name": str(payload["canonical_name"]),
                                "aliases": list(payload.get("aliases") or []),
                                "entity_type": str(payload["entity_type"]),
                                "normalization_confidence": float(
                                    payload["normalization_confidence"]
                                ),
                                "graph_version": self.graph_version,
                            },
                        )
                    for assertion_payload in self.assertion_payloads_by_passage.get(
                        passage_id, []
                    ):
                        assertion_id = str(assertion_payload["assertion_id"])
                        kg_nodes[assertion_id] = EntityNode(
                            name=assertion_id,
                            label="EvidenceAssertion",
                            properties={
                                **assertion_payload,
                                "graph_version": self.graph_version,
                            },
                        )
                        kg_relations.append(
                            Relation(
                                label="SUPPORTED_BY",
                                source_id=assertion_id,
                                target_id=passage_id,
                                properties={
                                    "evidence_char_start": int(
                                        assertion_payload["evidence_char_start"]
                                    ),
                                    "evidence_char_end": int(
                                        assertion_payload["evidence_char_end"]
                                    ),
                                    "graph_version": self.graph_version,
                                },
                            )
                        )
                        for binding in self.binding_payloads_by_assertion.get(
                            assertion_id, []
                        ):
                            entity_id = str(binding["entity_id"])
                            role_value = str(binding["role"])
                            relation_properties = {
                                "role": role_value,
                                "mention_text": str(binding.get("mention_text") or ""),
                                "mention_start": (
                                    int(binding["mention_start"])
                                    if binding.get("mention_start") is not None
                                    else -1
                                ),
                                "mention_end": (
                                    int(binding["mention_end"])
                                    if binding.get("mention_end") is not None
                                    else -1
                                ),
                                "binding_confidence": float(binding["binding_confidence"]),
                                "assertion_id": assertion_id,
                                "derived": False,
                                "graph_version": self.graph_version,
                            }
                            kg_relations.append(
                                Relation(
                                    label="PARTICIPATES_IN",
                                    source_id=entity_id,
                                    target_id=assertion_id,
                                    properties=relation_properties,
                                )
                            )
                            semantic_labels = {
                                "time_window": "OCCURS_WITHIN",
                                "electrode_or_roi": "LOCALIZED_TO",
                                "brain_region": "LOCALIZED_TO",
                                "paradigm": "OBSERVED_IN",
                                "condition": "HAS_CONDITION",
                                "measurement": "MEASURED_BY",
                                "population": "STUDIED_IN",
                                "cognitive_process": "REFERS_TO_PROCESS",
                                "procedure_step": "HAS_STEP",
                                "parameter_setting": "HAS_PARAMETER",
                            }
                            semantic_label = semantic_labels.get(role_value)
                            if semantic_label:
                                kg_relations.append(
                                    Relation(
                                        label=semantic_label,
                                        source_id=assertion_id,
                                        target_id=entity_id,
                                        properties={
                                            **relation_properties,
                                            "derived": True,
                                            "grounded_by": assertion_id,
                                        },
                                    )
                                )
                    node.metadata[KG_NODES_KEY] = list(kg_nodes.values())
                    node.metadata[KG_RELATIONS_KEY] = kg_relations
                    node.metadata["eeg_kg_extractor"] = "validated-eeg-schema-v3"
                return nodes

        return EEGValidatedKGExtractor(
            entity_payloads=entity_payloads,
            entity_ids_by_passage=dict(entity_ids_by_passage),
            assertion_payloads_by_passage=dict(assertion_payloads_by_passage),
            binding_payloads_by_assertion=dict(binding_payloads_by_assertion),
            graph_version=graph_version,
        )

    def _version_dir(self, graph_version: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in graph_version)
        return self.settings.resolved_llamaindex_graph_dir / safe

    def _graph_path(self, graph_version: str) -> Path:
        return self._version_dir(graph_version) / "property_graph.json"

    def has_staged_version(self, graph_version: str) -> bool:
        """Return whether a complete graph artifact is available for activation.

        A production LlamaIndex build is complete only after both the property
        graph and its manifest are persisted.  Minimal runtimes without the
        optional dependency persist ``projection.json`` instead.  Merely having
        a version directory is insufficient because a failed build can leave
        ingestion-pipeline files behind.
        """

        version_dir = self._version_dir(graph_version)
        production_ready = self._graph_path(graph_version).is_file() and (
            version_dir / "manifest.json"
        ).is_file()
        fallback_ready = (version_dir / "projection.json").is_file()
        return production_ready or fallback_ready

    @property
    def active_manifest_path(self) -> Path:
        return self.settings.resolved_llamaindex_graph_dir / "active.json"

    def active_version(self) -> str | None:
        try:
            payload = json.loads(self.active_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return None
        value = payload.get("graph_version") if isinstance(payload, dict) else None
        return str(value) if value else None

    async def build_version(
        self,
        *,
        graph_version: str,
        sources: dict[str, SourceDocument],
        passages: Sequence[Passage],
        entities: Sequence[Entity],
        assertions: Sequence[EvidenceAssertion],
        bindings: Sequence[AssertionBinding],
    ) -> dict[str, int]:
        """Persist a staged LlamaIndex PropertyGraphIndex for one immutable version."""

        version_dir = self._version_dir(graph_version)
        if version_dir.exists():
            shutil.rmtree(version_dir)
        version_dir.mkdir(parents=True, exist_ok=True)
        if not self.property_graph_available:
            projection = self._projection_payload(
                graph_version, sources, passages, entities, assertions, bindings
            )
            (version_dir / "projection.json").write_text(
                json.dumps(projection, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if self.settings.llamaindex_required:
                raise RagError(
                    ErrorCode.DEPENDENCY_MISSING,
                    "llama-index-core is required but not installed",
                )
            return {"nodes": 0, "relations": 0, "available": 0}
        return await asyncio.to_thread(
            self._build_sync,
            graph_version,
            sources,
            list(passages),
            list(entities),
            list(assertions),
            list(bindings),
        )

    def _build_sync(
        self,
        graph_version: str,
        sources: dict[str, SourceDocument],
        passages: list[Passage],
        entities: list[Entity],
        assertions: list[EvidenceAssertion],
        bindings: list[AssertionBinding],
    ) -> dict[str, int]:
        (
            PropertyGraphIndex,
            SimplePropertyGraphStore,
            _ChunkNode,
            EntityNode,
            Relation,
            helpers,
        ) = self._property_graph_imports()
        _ImplicitPathExtractor, MockLLM = helpers
        from llama_index.core.ingestion import IngestionPipeline
        from llama_index.core.schema import TextNode, TransformComponent
        from llama_index.core.storage.docstore import SimpleDocumentStore

        class EEGPassageMetadataTransform(TransformComponent):
            graph_version: str

            @classmethod
            def class_name(cls) -> str:
                return "EEGPassageMetadataTransform"

            def __call__(self, nodes: list[Any], **kwargs: Any) -> list[Any]:
                del kwargs
                for node in nodes:
                    node.metadata = {
                        **dict(getattr(node, "metadata", {}) or {}),
                        "eeg_domain": True,
                        "eeg_graph_schema_version": self.settings_schema,
                        "graph_version": self.graph_version,
                    }
                return nodes

            @property
            def settings_schema(self) -> str:
                return owner_schema

        store = SimplePropertyGraphStore()
        sorted_passages = sorted(passages, key=lambda item: item.passage_id)
        text_nodes = [
            TextNode(
                id_=passage.passage_id,
                text=passage.text,
                metadata={
                    "passage_id": passage.passage_id,
                    "source_id": passage.source_id,
                    "section_title": passage.section_title or "",
                    "section_path": passage.section_path,
                    "passage_type": passage.passage_type.value,
                    "page_start": passage.page_start or 0,
                    "page_end": passage.page_end or 0,
                    "content_hash": passage.content_hash,
                    "graph_version": graph_version,
                },
            )
            for passage in sorted_passages
        ]
        owner_schema = self.settings.llamaindex_graph_schema_version
        pipeline = IngestionPipeline(
            transformations=[EEGPassageMetadataTransform(graph_version=graph_version)],
            docstore=SimpleDocumentStore(),
        )
        processed_nodes = pipeline.run(nodes=text_nodes, show_progress=False)
        pipeline_dir = self._version_dir(graph_version) / "ingestion_pipeline"
        pipeline.persist(str(pipeline_dir))

        kg_extractor = self._validated_kg_transformer(
            entities, assertions, bindings, graph_version
        )
        # LlamaIndex owns ingestion and PropertyGraphIndex construction.  The
        # project-specific extractor is a TransformComponent that writes the
        # canonical KG_NODES_KEY/KG_RELATIONS_KEY metadata consumed by the index.
        index = PropertyGraphIndex(
            nodes=processed_nodes,
            property_graph_store=store,
            llm=MockLLM(max_tokens=1),
            kg_extractors=[kg_extractor],
            use_async=False,
            embed_model=None,
            embed_kg_nodes=False,
            show_progress=False,
        )
        store = index.property_graph_store

        source_nodes: list[Any] = []
        source_relations: list[Any] = []
        for source in sorted(sources.values(), key=lambda item: item.source_id):
            source_nodes.append(
                EntityNode(
                    name=source.source_id,
                    label="SourceDocument",
                    properties={
                        "source_id": source.source_id,
                        "title": source.title,
                        "document_type": source.document_type.value,
                        "language": source.language,
                        "doi": source.doi or "",
                        "canonical_url": source.canonical_url or "",
                        "graph_version": graph_version,
                    },
                )
            )
        for passage in sorted_passages:
            source_relations.append(
                Relation(
                    label="IN_SOURCE",
                    source_id=passage.passage_id,
                    target_id=passage.source_id,
                    properties={"graph_version": graph_version},
                )
            )
        store.upsert_nodes(source_nodes)
        store.upsert_relations(source_relations)

        node_count = len(sources) + len(passages) + len(entities) + len(assertions)
        semantic_binding_count = sum(
            1
            for binding in bindings
            if binding.role.value
            in {
                "time_window",
                "electrode_or_roi",
                "brain_region",
                "paradigm",
                "condition",
                "measurement",
                "population",
                "cognitive_process",
                "procedure_step",
                "parameter_setting",
            }
        )
        relation_count = (
            len(passages)
            + len(assertions)
            + len(bindings)
            + semantic_binding_count
        )
        path = self._graph_path(graph_version)
        store.persist(str(path))
        manifest = {
            "graph_version": graph_version,
            "framework": "llamaindex",
            "framework_version": self.framework_version,
            "schema_version": self.settings.llamaindex_graph_schema_version,
            "backend": self.backend_name,
            "ingestion_pipeline": "IngestionPipeline",
            "kg_extractor": "EEGValidatedKGExtractor-v4",
            "node_count": node_count,
            "relation_count": relation_count,
            "assertion_count": len(assertions),
            "binding_count": len(bindings),
        }
        (path.parent / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._loaded_version = graph_version
        self._index = index
        self._store = store
        return {"nodes": node_count, "relations": relation_count, "available": 1}

    async def activate_version(self, graph_version: str) -> None:
        if not self.has_staged_version(graph_version):
            raise RagError(ErrorCode.INDEX_NOT_READY, "staged LlamaIndex graph is missing")
        payload = {
            "graph_version": graph_version,
            "framework_version": self.framework_version,
            "schema_version": self.settings.llamaindex_graph_schema_version,
        }
        temporary = self.active_manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, self.active_manifest_path)
        self._invalidate_runtime_caches()
        await self.cleanup_old_versions(graph_version)

    async def rollback_active_version(self, previous_version: str | None) -> None:
        """Restore the previous active graph manifest after a publish failure."""

        if previous_version:
            version_dir = self._version_dir(previous_version)
            if not version_dir.is_dir():
                raise RagError(
                    ErrorCode.INDEX_NOT_READY,
                    "previous LlamaIndex graph version is unavailable for rollback",
                )
            payload = {
                "graph_version": previous_version,
                "framework_version": self.framework_version,
                "schema_version": self.settings.llamaindex_graph_schema_version,
            }
            temporary = self.active_manifest_path.with_suffix(".rollback.tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, self.active_manifest_path)
        else:
            self.active_manifest_path.unlink(missing_ok=True)
        self._invalidate_runtime_caches()

    async def discard_version(self, graph_version: str) -> None:
        shutil.rmtree(self._version_dir(graph_version), ignore_errors=True)

    async def cleanup_old_versions(self, active_version: str) -> None:
        root = self.settings.resolved_llamaindex_graph_dir
        dirs = sorted(
            [item for item in root.iterdir() if item.is_dir()],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        keep = {self._version_dir(active_version).name}
        for item in dirs:
            if len(keep) < self.settings.llamaindex_cleanup_keep_versions:
                keep.add(item.name)
                continue
            if item.name not in keep:
                shutil.rmtree(item, ignore_errors=True)

    async def run_workflow(
        self,
        retriever: Any,
        query: str,
        *,
        filters: RetrievalFilters | None,
        run_context: Any | None,
        graph_strategy: str = "graphrag",
    ) -> Any:
        """Run normalized EEG retrieval through Workflow and BaseRetriever APIs."""

        workflow_capability = probe_workflow_api()
        if not workflow_capability.available:
            if self.settings.llamaindex_required:
                raise RagError(ErrorCode.DEPENDENCY_MISSING, workflow_capability.detail)
            outcome = await retriever.retrieve(
                query,
                filters=filters,
                run_context=run_context,
                graph_strategy=graph_strategy,
            )
            outcome.warnings = list(
                dict.fromkeys([*outcome.warnings, ErrorCode.LLAMAINDEX_UNAVAILABLE.value])
            )
            outcome.degraded_components = list(
                dict.fromkeys([*outcome.degraded_components, "llamaindex"])
            )
            return outcome

        from llama_index.core import QueryBundle
        from llama_index.core.retrievers import BaseRetriever
        from llama_index.core.schema import NodeWithScore, TextNode
        from rag.llamaindex.workflows_runtime import EEGGraphRAGWorkflow

        class EEGHybridRetrieverAdapter(BaseRetriever):
            """Expose the constrained hybrid retriever through BaseRetriever."""

            def __init__(self) -> None:
                super().__init__()
                self.last_outcome: Any | None = None

            async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                outcome = await retriever.retrieve(
                    query_bundle.query_str,
                    filters=filters,
                    run_context=run_context,
                    graph_strategy=graph_strategy,
                )
                self.last_outcome = outcome
                return [
                    NodeWithScore(
                        node=TextNode(
                            id_=candidate.passage_id,
                            text=candidate.text,
                            metadata={
                                "passage_id": candidate.passage_id,
                                "source_id": candidate.source_id,
                                "retrieval_sources": candidate.retrieval_sources,
                                "route": outcome.route.value,
                            },
                        ),
                        score=candidate.rrf_score + candidate.graph_score,
                    )
                    for candidate in outcome.candidates
                ]

            def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    return asyncio.run(self._aretrieve(query_bundle))
                raise RuntimeError("Use aretrieve inside the LlamaIndex Workflow")

        adapter = EEGHybridRetrieverAdapter()
        workflow = EEGGraphRAGWorkflow(
            owner=self,
            retriever=retriever,
            adapter=adapter,
            timeout=self.settings.llamaindex_workflow_timeout_seconds,
        )
        try:
            return await workflow.run(query=query)
        except Exception as exc:
            raise classify_llamaindex_error(
                exc,
                default=ErrorCode.LLAMAINDEX_WORKFLOW_FAILED,
                context="LlamaIndex retrieval Workflow failed",
            ) from exc

    def _invalidate_runtime_caches(self) -> None:
        """Drop graph, binding, and result caches after a version transition."""

        with self._load_lock:
            self._loaded_version = None
            self._index = None
            self._store = None
        self._binding_index = None
        self._result_cache.clear()

    async def warmup(self) -> dict[str, int | str]:
        """Preload the active graph and binding index outside the first request."""

        if not self.settings.llamaindex_enabled or not self.property_graph_available:
            return {"status": "disabled", "bindings": 0}
        graph_version = await self.repository.get_meta("graph_version")
        if not graph_version:
            return {"status": "not_ready", "bindings": 0}
        try:
            await asyncio.to_thread(self._load_sync, graph_version)
            binding_index = await self._get_binding_index(graph_version)
        except RagError as exc:
            if self.settings.llamaindex_required:
                raise
            return {
                "status": "not_ready",
                "graph_version": graph_version,
                "bindings": 0,
                "error_code": exc.code,
            }
        return {
            "status": "ready",
            "graph_version": graph_version,
            "bindings": binding_index.binding_count,
        }

    @staticmethod
    def _build_binding_index(
        graph_version: str,
        bindings: Sequence[AssertionBinding],
    ) -> _BindingIndex:
        """Group bindings once so query traversal avoids scanning the full table."""

        grouped: dict[str, list[AssertionBinding]] = defaultdict(list)
        degree: dict[str, int] = defaultdict(int)
        for binding in bindings:
            grouped[binding.assertion_id].append(binding)
            degree[binding.entity_id] += 1
        return _BindingIndex(
            graph_version=graph_version,
            by_assertion={
                assertion_id: tuple(items)
                for assertion_id, items in grouped.items()
            },
            degree_by_entity=dict(degree),
            binding_count=len(bindings),
        )

    async def _get_binding_index(self, graph_version: str) -> _BindingIndex:
        """Return the per-version binding index, loading it at most once."""

        cached = self._binding_index
        if cached is not None and cached.graph_version == graph_version:
            return cached
        async with self._binding_lock:
            cached = self._binding_index
            if cached is not None and cached.graph_version == graph_version:
                return cached
            bindings = await self.repository.list_assertion_bindings(graph_version)
            built = await asyncio.to_thread(
                self._build_binding_index, graph_version, bindings
            )
            self._binding_index = built
            return built

    def _cache_key(
        self,
        graph_version: str,
        plan: QueryGraphPlan,
        filters: RetrievalFilters | None,
        max_assertions: int,
        max_paths: int,
        max_passages: int,
    ) -> str:
        """Create a stable key for versioned, bounded graph retrieval."""

        payload = {
            "graph_version": graph_version,
            "plan": plan.model_dump(mode="json"),
            "filters": filters.model_dump(mode="json") if filters else None,
            "max_assertions": max_assertions,
            "max_paths": max_paths,
            "max_passages": max_passages,
            "schema": self.settings.llamaindex_graph_schema_version,
        }
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @staticmethod
    def _clone_result(
        result: tuple[list[GraphPath], list[SearchCandidate], bool],
    ) -> tuple[list[GraphPath], list[SearchCandidate], bool]:
        """Protect cached Pydantic models from downstream score mutation."""

        paths, candidates, limited = result
        return (
            [item.model_copy(deep=True) for item in paths],
            [item.model_copy(deep=True) for item in candidates],
            limited,
        )

    async def _get_cached_result(
        self, key: str
    ) -> tuple[list[GraphPath], list[SearchCandidate], bool] | None:
        if not self.settings.graph_result_cache_enabled:
            return None
        now = time.monotonic()
        async with self._result_cache_lock:
            entry = self._result_cache.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                self._result_cache.pop(key, None)
                return None
            self._result_cache.move_to_end(key)
            return self._clone_result(entry.value)

    async def _put_cached_result(
        self,
        key: str,
        result: tuple[list[GraphPath], list[SearchCandidate], bool],
    ) -> None:
        if not self.settings.graph_result_cache_enabled:
            return
        entry = _GraphCacheEntry(
            expires_at=time.monotonic()
            + self.settings.graph_result_cache_ttl_seconds,
            value=self._clone_result(result),
        )
        async with self._result_cache_lock:
            self._result_cache[key] = entry
            self._result_cache.move_to_end(key)
            while len(self._result_cache) > self.settings.graph_result_cache_max_entries:
                self._result_cache.popitem(last=False)

    async def expand(
        self,
        plan: QueryGraphPlan,
        *,
        filters: RetrievalFilters | None,
        max_assertions: int,
        max_paths: int,
        max_passages: int,
    ) -> tuple[list[GraphPath], list[SearchCandidate], bool]:
        """Run cached, bounded, and cooperatively cancellable graph recall."""

        if not plan.seed_entity_ids:
            return [], [], False
        if not self.property_graph_available:
            return await self.repository.graph_expand(
                plan.seed_entity_ids,
                max_assertions=max_assertions,
                max_paths=max_paths,
                max_passages=max_passages,
                filters=filters,
            )

        graph_version = await self.repository.get_meta("graph_version")
        if not graph_version:
            return [], [], False
        cache_key = self._cache_key(
            graph_version, plan, filters, max_assertions, max_paths, max_passages
        )
        cached = await self._get_cached_result(cache_key)
        if cached is not None:
            return cached

        binding_index = await self._get_binding_index(graph_version)
        await asyncio.to_thread(self._load_sync, graph_version)

        cancel_event = threading.Event()
        traversal_task = asyncio.create_task(
            asyncio.to_thread(
                self._expand_sync,
                plan,
                max_assertions,
                max_paths,
                max_passages,
                binding_index,
                cancel_event,
            )
        )
        try:
            traversal = await traversal_task
        except asyncio.CancelledError:
            cancel_event.set()
            traversal_task.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None
            )
            raise

        result = await self._hydrate_traversal(traversal, filters)
        await self._put_cached_result(cache_key, result)
        return self._clone_result(result)

    def _load_sync(self, graph_version: str) -> None:
        """Load one graph version once, even under concurrent cold requests."""

        if self._loaded_version == graph_version and self._store is not None:
            return
        with self._load_lock:
            if self._loaded_version == graph_version and self._store is not None:
                return
            (
                PropertyGraphIndex,
                SimplePropertyGraphStore,
                _ChunkNode,
                _EntityNode,
                _Relation,
                helpers,
            ) = self._property_graph_imports()
            ImplicitPathExtractor, MockLLM = helpers

            path = self._graph_path(graph_version)
            if not path.is_file():
                raise RagError(
                    ErrorCode.INDEX_NOT_READY,
                    "active LlamaIndex property graph is missing",
                )
            store = SimplePropertyGraphStore.from_persist_path(str(path))
            index = PropertyGraphIndex.from_existing(
                property_graph_store=store,
                llm=MockLLM(max_tokens=1),
                kg_extractors=[ImplicitPathExtractor()],
                use_async=False,
                embed_model=None,
                embed_kg_nodes=False,
            )
            self._loaded_version = graph_version
            self._index = index
            self._store = index.property_graph_store

    def _expand_sync(
        self,
        plan: QueryGraphPlan,
        max_assertions: int,
        max_paths: int,
        max_passages: int,
        binding_index: _BindingIndex,
        cancel_event: threading.Event,
    ) -> _GraphTraversalResult:
        """Traverse the in-memory graph without performing SQLite I/O."""

        def cancelled() -> bool:
            return cancel_event.is_set()

        empty = _GraphTraversalResult([], [], {}, {}, False)
        if cancelled():
            return empty
        store = self._store
        if store is None:
            return empty
        seed_nodes = store.get(ids=plan.seed_entity_ids)
        if not seed_nodes or cancelled():
            return empty
        triplets = store.get_rel_map(
            seed_nodes, depth=plan.max_depth, limit=max_assertions * 4
        )
        if cancelled():
            return empty
        assertion_nodes: dict[str, Any] = {}
        passage_by_assertion: dict[str, str] = {}
        degree_by_entity = binding_index.degree_by_entity
        authoritative_by_assertion = binding_index.by_assertion

        for source, relation, target in triplets:
            if cancelled():
                return empty
            label = str(getattr(relation, "label", ""))
            source_id = self._node_id(source)
            target_id = self._node_id(target)
            if label == "PARTICIPATES_IN":
                assertion_nodes[target_id] = target
            elif label == "SUPPORTED_BY":
                passage_by_assertion[source_id] = target_id
                assertion_nodes[source_id] = source

        allowed_roles = {role.value for role in plan.allowed_roles}
        allowed_predicates = set(plan.allowed_predicates)
        paths: list[GraphPath] = []
        per_entity: dict[str, int] = defaultdict(int)
        per_predicate: dict[str, int] = defaultdict(int)
        per_source: dict[str, int] = defaultdict(int)
        best_assertion_by_passage: dict[str, dict[str, Any]] = {}
        limited = False
        seen_semantic_paths: set[tuple[str, str, str, tuple[str, ...]]] = set()

        for assertion_id in sorted(assertion_nodes):
            if cancelled():
                limited = True
                break
            assertion = assertion_nodes[assertion_id]
            props = dict(getattr(assertion, "properties", {}) or {})
            if props.get("validation_status") != ValidationStatus.ACCEPTED.value:
                continue
            if bool(props.get("negated")) or str(props.get("claim_context") or "") == "hypothesis":
                continue
            if is_invalid_assertion(props):
                continue
            validation_warnings = {str(item) for item in props.get("validation_warnings") or []}
            if validation_warnings.intersection(
                {
                    "TEMPORAL_IS_TIME_NOT_BRAIN_REGION",
                    "LOCALIZATION_NOT_LITERAL",
                    "COMPONENT_INTERPRETATION_REJECTED_BY_SOURCE",
                }
            ):
                continue
            confidence = float(props.get("extraction_confidence") or 0.0)
            if confidence < self.settings.llamaindex_assertion_min_confidence:
                continue
            predicate = str(props.get("predicate") or "")
            if allowed_predicates and predicate not in allowed_predicates:
                continue
            component_context_text = " ".join(
                str(props.get(field) or "")
                for field in (
                    "subject",
                    "object",
                    "erp_component_or_band",
                    "condition_comparison",
                    "limitations",
                    "evidence_text",
                )
            )
            actual_component_contexts = classify_component_contexts(
                component_context_text
            )
            actual_component_context = (
                actual_component_contexts[0]
                if actual_component_contexts
                else ComponentContext.UNKNOWN
            )
            component_context_weight = self._component_context_weight(
                plan,
                actual_component_contexts,
            )
            passage_id = passage_by_assertion.get(assertion_id) or str(props.get("passage_id") or "")
            source_id = str(props.get("source_id") or "")
            if not passage_id:
                continue
            assertion_bindings = authoritative_by_assertion.get(assertion_id, ())
            for binding in assertion_bindings:
                if cancelled():
                    limited = True
                    break
                entity_id = binding.entity_id
                if entity_id not in plan.seed_entity_ids:
                    continue
                role_value = binding.role.value
                if allowed_roles and role_value not in allowed_roles:
                    continue
                binding_confidence = binding.binding_confidence
                if binding_confidence < self.settings.llamaindex_binding_min_confidence:
                    continue
                role = AssertionRole(role_value)
                property_context_score = self._context_match(plan, props)
                assertion_entity_ids = {item.entity_id for item in assertion_bindings}
                seed_coverage = (
                    len(assertion_entity_ids.intersection(plan.seed_entity_ids))
                    / len(plan.seed_entity_ids)
                    if plan.seed_entity_ids
                    else 1.0
                )
                context_score = max(property_context_score, seed_coverage)
                requested_roles = self._requested_role_values(plan)
                assertion_roles = {item.role.value for item in assertion_bindings}
                if props.get("time_window"):
                    assertion_roles.add(AssertionRole.TIME_WINDOW.value)
                if props.get("electrode_or_roi"):
                    assertion_roles.add(AssertionRole.ELECTRODE_OR_ROI.value)
                if props.get("brain_region"):
                    assertion_roles.add(AssertionRole.BRAIN_REGION.value)
                if props.get("paradigm"):
                    assertion_roles.add(AssertionRole.PARADIGM.value)
                target_role_coverage = (
                    len(requested_roles.intersection(assertion_roles)) / len(requested_roles)
                    if requested_roles
                    else 1.0
                )
                if (
                    self.settings.graph_require_target_role_coverage
                    and requested_roles
                    and target_role_coverage <= 0.0
                ):
                    continue
                if (
                    plan.strict_component_context
                    and component_context_weight
                    <= self.settings.component_context_strict_mismatch_weight
                ):
                    continue
                hub_penalty = 1.0 / math.log2(
                    2.0 + max(1, degree_by_entity[entity_id])
                )
                role_weight = 0.30 + 0.70 * target_role_coverage
                predicate_weight = {
                    "occurs_within": 1.25,
                    "localized_to": 1.25,
                    "observed_over": 1.15,
                    "observed_in": 1.15,
                    "differs_between": 1.10,
                    "predicts": 1.0,
                    "reflects": 0.95,
                    "associated_with": 0.75,
                    "has_step": 1.10,
                    "has_parameter": 1.10,
                }.get(predicate, 0.85)
                claim_context = str(props.get("claim_context") or "result")
                context_weight = {
                    "result": self.settings.llamaindex_result_context_weight,
                    "background": self.settings.llamaindex_background_context_weight,
                    "method": self.settings.llamaindex_method_context_weight,
                    "recommendation": 0.90,
                    "limitation": 0.75,
                    "hypothesis": self.settings.llamaindex_hypothesis_context_weight,
                }.get(claim_context, 0.80)
                extraction_method_weight = {
                    "rule": 1.00,
                    "local_model": 0.90,
                }.get(str(props.get("extraction_method") or ""), 0.85)
                qualifier_weight = min(
                    1.12,
                    1.0
                    + (0.05 if props.get("time_window") else 0.0)
                    + (0.05 if props.get("statistical_context") else 0.0),
                )
                warning_weight = max(
                    0.75,
                    1.0 - 0.05 * len(props.get("validation_warnings") or []),
                )
                path_score = (
                    binding_confidence
                    * confidence
                    * extraction_method_weight
                    * qualifier_weight
                    * warning_weight
                    * role_weight
                    * predicate_weight
                    * context_weight
                    * component_context_weight
                    * (0.30 + 0.70 * context_score)
                    * (0.40 + 0.60 * seed_coverage)
                    * hub_penalty
                )
                related = sorted(
                    {item.entity_id for item in assertion_bindings if item.entity_id != entity_id}
                )
                semantic_probe = GraphPath(
                    entity_id=entity_id,
                    assertion_id=assertion_id,
                    passage_id=passage_id,
                    depth=plan.max_depth,
                    role=role,
                    predicate=predicate,
                    related_entity_ids=related,
                    assertion_confidence=confidence,
                    context_match_score=context_score,
                    path_score=path_score,
                )
                semantic_key = graph_path_semantic_key(semantic_probe)
                if semantic_key in seen_semantic_paths:
                    continue
                if per_entity[entity_id] >= self.settings.llamaindex_max_assertions_per_entity:
                    limited = True
                    continue
                if per_predicate[predicate] >= self.settings.llamaindex_max_assertions_per_predicate:
                    limited = True
                    continue
                if source_id and per_source[source_id] >= self.settings.llamaindex_max_assertions_per_source:
                    limited = True
                    continue
                seen_semantic_paths.add(semantic_key)
                per_entity[entity_id] += 1
                per_predicate[predicate] += 1
                if source_id:
                    per_source[source_id] += 1
                previous_best = best_assertion_by_passage.get(passage_id)
                if previous_best is None or path_score > float(previous_best.get("path_score") or 0.0):
                    best_assertion_by_passage[passage_id] = {
                        **props,
                        "assertion_id": assertion_id,
                        "path_score": path_score,
                        "seed_coverage": seed_coverage,
                        "target_role_coverage": target_role_coverage,
                        "component_context": actual_component_context.value,
                        "component_contexts": [
                            context.value for context in actual_component_contexts
                        ],
                        "component_context_weight": component_context_weight,
                        "requested_component_context": (
                            plan.preferred_component_context.value
                            if plan.preferred_component_context is not None
                            else None
                        ),
                        "related_entity_ids": related,
                    }
                paths.append(
                    GraphPath(
                        entity_id=entity_id,
                        assertion_id=assertion_id,
                        passage_id=passage_id,
                        depth=plan.max_depth,
                        role=role,
                        predicate=predicate,
                        related_entity_ids=related,
                        assertion_confidence=confidence,
                        context_match_score=context_score,
                        path_score=path_score,
                        explanation=(
                            f'Matched entity "{entity_id}" as {role.value}; '
                            f'predicate={predicate}; seed_coverage={seed_coverage:.2f}; '
                            f'target_role_coverage={target_role_coverage:.2f}; '
                            f'component_context={actual_component_context.value}; '
                            f'component_contexts={[context.value for context in actual_component_contexts]}; '
                            f'component_context_weight={component_context_weight:.2f}; '
                            f'claim_context={claim_context}; '
                            f'grounded in Passage {passage_id}.'
                        ),
                    )
                )
                if len(paths) > max_paths:
                    break
            if len(paths) > max_paths or cancelled():
                break

        paths = deduplicate_graph_paths(paths)
        if len(paths) > max_paths:
            limited = True
        paths = paths[:max_paths]
        passage_scores: dict[str, float] = defaultdict(float)
        for path in paths:
            passage_scores[path.passage_id] = max(
                passage_scores[path.passage_id], path.path_score
            )
        ranked_passage_ids = [
            item[0]
            for item in sorted(
                passage_scores.items(), key=lambda item: (-item[1], item[0])
            )
        ]
        if len(ranked_passage_ids) > max_passages:
            limited = True
        return _GraphTraversalResult(
            paths=paths,
            ranked_passage_ids=ranked_passage_ids[:max_passages],
            passage_scores=dict(passage_scores),
            best_assertion_by_passage=best_assertion_by_passage,
            limited=limited or cancelled(),
        )

    async def _hydrate_traversal(
        self,
        traversal: _GraphTraversalResult,
        filters: RetrievalFilters | None,
    ) -> tuple[list[GraphPath], list[SearchCandidate], bool]:
        """Fetch authoritative passage/source records without nested event loops."""

        passages = await self.repository.get_passages(traversal.ranked_passage_ids)
        source_map = await self.repository.get_sources(
            item.source_id for item in passages
        )
        filtered: list[Passage] = []
        for passage in passages:
            source = source_map.get(passage.source_id)
            if source is None:
                continue
            if filters and not self.repository._matches_filters(source, passage, filters):
                continue
            filtered.append(passage)
        allowed_passages = {item.passage_id for item in filtered}
        paths = [
            item.model_copy(deep=True)
            for item in traversal.paths
            if item.passage_id in allowed_passages
        ]
        candidates = [
            SearchCandidate(
                passage_id=passage.passage_id,
                source_id=passage.source_id,
                text=passage.text,
                section_title=passage.section_title,
                page_start=passage.page_start,
                page_end=passage.page_end,
                retrieval_sources=["graph"],
                graph_score=traversal.passage_scores[passage.passage_id],
                metadata={
                    **passage.metadata,
                    "graph_framework": "llamaindex",
                    "graph_schema_version": self.settings.llamaindex_graph_schema_version,
                    "graph_assertion": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ),
                    "matched_entities": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("related_entity_ids", []),
                    "time_window": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("time_window"),
                    "electrode_or_roi": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("electrode_or_roi"),
                    "brain_region": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("brain_region"),
                    "paradigm": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("paradigm"),
                    "claim_context": traversal.best_assertion_by_passage.get(
                        passage.passage_id, {}
                    ).get("claim_context"),
                },
            )
            for passage in filtered
        ]
        return paths, candidates, traversal.limited

    @staticmethod
    def _node_id(node: Any) -> str:
        return str(getattr(node, "id", None) or getattr(node, "name", ""))

    @staticmethod
    def _requested_role_values(plan: QueryGraphPlan) -> set[str]:
        mapping = {
            "BrainRegion": AssertionRole.BRAIN_REGION.value,
            "ElectrodeOrROI": AssertionRole.ELECTRODE_OR_ROI.value,
            "TimeWindow": AssertionRole.TIME_WINDOW.value,
            "Paradigm": AssertionRole.PARADIGM.value,
            "Condition": AssertionRole.CONDITION.value,
            "CognitiveProcess": AssertionRole.COGNITIVE_PROCESS.value,
            "Measurement": AssertionRole.MEASUREMENT.value,
            "Population": AssertionRole.POPULATION.value,
        }
        return {
            mapping[item.value]
            for item in plan.requested_entity_types
            if item.value in mapping
        }

    def _component_context_weight(
        self,
        plan: QueryGraphPlan,
        actual: ComponentContext | Sequence[ComponentContext],
    ) -> float:
        """Return a query-time ERP component multiplier without mutating the graph."""

        if not self.settings.component_context_constraints_enabled:
            return 1.0
        preferred = plan.preferred_component_context
        if preferred is None:
            return 1.0
        actual_contexts = (
            (actual,) if isinstance(actual, ComponentContext) else tuple(actual)
        )
        intent = ComponentIntent(
            preferred=preferred,
            compatible=tuple(plan.compatible_component_contexts),
            disfavored=tuple(plan.disfavored_component_contexts),
            strict=plan.strict_component_context,
        )
        match_kind = component_match_kind(intent, actual_contexts)
        if match_kind is ComponentMatchKind.EXACT:
            return self.settings.component_context_match_boost
        if match_kind is ComponentMatchKind.COMPATIBLE:
            return self.settings.component_context_generic_weight
        if match_kind is ComponentMatchKind.MISMATCH:
            if plan.strict_component_context:
                return self.settings.component_context_strict_mismatch_weight
            return self.settings.component_context_soft_mismatch_weight
        return 1.0

    @staticmethod
    def _context_match(plan: QueryGraphPlan, props: dict[str, Any]) -> float:
        requested = {
            "paradigm": plan.paradigm,
            "measurement": plan.measurement,
            "time_window": plan.time_window,
            "electrode_or_roi": plan.electrode_or_roi,
            "population": plan.population,
        }
        scores: list[float] = []
        for field, wanted in requested.items():
            if not wanted:
                continue
            observed = str(props.get(field) or "").casefold()
            wanted_folded = str(wanted).casefold()
            scores.append(1.0 if wanted_folded in observed or observed in wanted_folded else 0.0)
        if plan.conditions:
            observed = str(props.get("condition_comparison") or "").casefold()
            scores.extend(1.0 if item.casefold() in observed else 0.0 for item in plan.conditions)
        return sum(scores) / len(scores) if scores else 1.0

    @staticmethod
    def _projection_payload(
        graph_version: str,
        sources: dict[str, SourceDocument],
        passages: Sequence[Passage],
        entities: Sequence[Entity],
        assertions: Sequence[EvidenceAssertion],
        bindings: Sequence[AssertionBinding],
    ) -> dict[str, Any]:
        """Auditable projection written when the optional dependency is unavailable."""

        return {
            "graph_version": graph_version,
            "sources": [item.model_dump(mode="json") for item in sources.values()],
            "passages": [item.model_dump(mode="json") for item in passages],
            "entities": [item.model_dump(mode="json") for item in entities],
            "assertions": [item.model_dump(mode="json") for item in assertions],
            "bindings": [item.model_dump(mode="json") for item in bindings],
        }
