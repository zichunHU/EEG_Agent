"""Transactional SQLite/FTS5/property-graph and Qdrant Passage repository."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

try:
    import aiosqlite
except ModuleNotFoundError:  # pragma: no cover - exercised only in minimal runtimes
    import sqlite3

    class _CompatCursor:
        def __init__(self, cursor: sqlite3.Cursor) -> None:
            self._cursor = cursor

        @property
        def rowcount(self) -> int:
            return self._cursor.rowcount

        async def fetchone(self) -> sqlite3.Row | None:
            return self._cursor.fetchone()

        async def fetchall(self) -> list[sqlite3.Row]:
            return self._cursor.fetchall()

    class _CompatConnection:
        def __init__(self, path: str | Path) -> None:
            self._path = path
            self._connection: sqlite3.Connection | None = None
            self._row_factory: Any = None

        def __await__(self):
            return self._open().__await__()

        async def _open(self) -> "_CompatConnection":
            if self._connection is None:
                self._connection = sqlite3.connect(self._path, check_same_thread=False)
                if self._row_factory is not None:
                    self._connection.row_factory = self._row_factory
            return self

        async def __aenter__(self) -> "_CompatConnection":
            return await self._open()

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            await self.close()

        @property
        def row_factory(self) -> Any:
            return self._row_factory

        @row_factory.setter
        def row_factory(self, value: Any) -> None:
            self._row_factory = value
            if self._connection is not None:
                self._connection.row_factory = value

        def _require(self) -> sqlite3.Connection:
            if self._connection is None:
                raise RuntimeError("connection is not open")
            return self._connection

        async def execute(self, sql: str, params: Any = ()) -> _CompatCursor:
            return _CompatCursor(self._require().execute(sql, params))

        async def executemany(self, sql: str, params: Any) -> _CompatCursor:
            return _CompatCursor(self._require().executemany(sql, params))

        async def executescript(self, sql: str) -> _CompatCursor:
            return _CompatCursor(self._require().executescript(sql))

        async def commit(self) -> None:
            self._require().commit()

        async def rollback(self) -> None:
            self._require().rollback()

        async def close(self) -> None:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    class _AioSqliteCompat:
        Error = sqlite3.Error
        Row = sqlite3.Row

        @staticmethod
        def connect(path: str | Path) -> _CompatConnection:
            return _CompatConnection(path)

    aiosqlite = _AioSqliteCompat()  # type: ignore[assignment]

import httpx

from rag.config import RagSettings
from rag.models import (
    Entity,
    ErrorCode,
    AssertionBinding,
    AssertionRole,
    EvidenceAssertion,
    GraphPath,
    Passage,
    RagError,
    RetrievalFilters,
    SearchCandidate,
    SourceDocument,
    SparseEmbedding,
    ValidationStatus,
)

_SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS rag_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    document_type TEXT NOT NULL,
    source_path TEXT NOT NULL,
    import_mode TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    zotero_library_type TEXT,
    zotero_library_id TEXT,
    zotero_item_key TEXT,
    zotero_attachment_key TEXT,
    zotero_collection_key TEXT,
    content_hash TEXT NOT NULL,
    doi TEXT,
    canonical_url TEXT,
    version TEXT NOT NULL,
    language TEXT NOT NULL,
    parser_name TEXT NOT NULL,
    parser_version TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sources_content_hash ON sources(content_hash);
CREATE INDEX IF NOT EXISTS idx_sources_zotero_attachment ON sources(zotero_attachment_key);
CREATE TABLE IF NOT EXISTS passages (
    passage_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    parent_passage_id TEXT,
    section_path_json TEXT NOT NULL,
    section_title TEXT,
    passage_type TEXT NOT NULL,
    text TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    content_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_passages_source ON passages(source_id);
CREATE INDEX IF NOT EXISTS idx_passages_hash ON passages(content_hash);
CREATE TABLE IF NOT EXISTS passage_versions (
    passage_id TEXT NOT NULL REFERENCES passages(passage_id) ON DELETE CASCADE,
    corpus_version TEXT NOT NULL,
    PRIMARY KEY (passage_id, corpus_version)
);
CREATE INDEX IF NOT EXISTS idx_passage_versions_version ON passage_versions(corpus_version);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_passages USING fts5(
    passage_id UNINDEXED,
    corpus_version UNINDEXED,
    source_id UNINDEXED,
    title,
    section_title,
    text,
    document_type,
    language,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT NOT NULL,
    graph_version TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    normalization_confidence REAL NOT NULL,
    PRIMARY KEY (entity_id, graph_version)
);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(canonical_name, graph_version);
CREATE TABLE IF NOT EXISTS passage_entities (
    passage_id TEXT NOT NULL REFERENCES passages(passage_id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL,
    graph_version TEXT NOT NULL,
    mentions_json TEXT NOT NULL,
    PRIMARY KEY (passage_id, entity_id, graph_version)
);
CREATE INDEX IF NOT EXISTS idx_passage_entities_entity
ON passage_entities(entity_id, graph_version);
CREATE TABLE IF NOT EXISTS assertions (
    assertion_id TEXT NOT NULL,
    graph_version TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    passage_id TEXT NOT NULL REFERENCES passages(passage_id),
    extraction_method TEXT NOT NULL DEFAULT 'rule',
    extraction_backend TEXT NOT NULL DEFAULT 'multi-sentence-rule-extractor',
    rule_version TEXT,
    prompt_version TEXT,
    supplement_reason TEXT,
    data_json TEXT NOT NULL,
    PRIMARY KEY (assertion_id, graph_version)
);
CREATE INDEX IF NOT EXISTS idx_assertions_passage ON assertions(passage_id, graph_version);
CREATE TABLE IF NOT EXISTS assertion_entities (
    assertion_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    graph_version TEXT NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (assertion_id, entity_id, graph_version, role)
);
CREATE INDEX IF NOT EXISTS idx_assertion_entities_entity
ON assertion_entities(entity_id, graph_version);
CREATE TABLE IF NOT EXISTS assertion_bindings (
    assertion_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    graph_version TEXT NOT NULL,
    role TEXT NOT NULL,
    mention_text TEXT,
    mention_start INTEGER,
    mention_end INTEGER,
    binding_confidence REAL NOT NULL,
    PRIMARY KEY (assertion_id, entity_id, graph_version, role, mention_start)
);
CREATE INDEX IF NOT EXISTS idx_assertion_bindings_entity
ON assertion_bindings(entity_id, graph_version, role);
"""


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _semantic_text(value: str | None) -> str:
    return " ".join((value or "").split()).casefold()


def assertion_semantic_key(assertion: EvidenceAssertion) -> tuple[str, ...]:
    """Stable semantic identity independent of extractor-generated assertion IDs."""

    return (
        assertion.source_id,
        assertion.passage_id,
        _semantic_text(assertion.subject),
        _semantic_text(assertion.predicate),
        _semantic_text(assertion.object),
        _semantic_text(assertion.time_window),
        _semantic_text(assertion.erp_component_or_band),
        _semantic_text(assertion.measurement),
        _semantic_text(assertion.electrode_or_roi),
        _semantic_text(assertion.paradigm),
        _semantic_text(assertion.condition_comparison),
        _semantic_text(assertion.direction),
        _semantic_text(assertion.population),
        _semantic_text(assertion.statistical_context),
    )


def _semantic_assertion_id(
    key: tuple[str, ...],
    *,
    salt: int = 0,
) -> str:
    """Generate a deterministic ID for legacy assertion-ID collisions.

    Older extraction caches generated IDs from only passage offsets and the
    subject/predicate/object triple. Qualifier variants could therefore share
    one ID. The complete semantic key is used as a migration identity during
    graph-only rebuilds so no assertion is discarded.
    """

    material: object = key if salt == 0 else [*key, f"collision-salt:{salt}"]
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"ast_{hashlib.sha256(encoded).hexdigest()[:32]}"


def _assertion_preference(assertion: EvidenceAssertion) -> tuple[Any, ...]:
    qualifier_count = sum(
        bool(value)
        for value in (
            assertion.time_window,
            assertion.erp_component_or_band,
            assertion.measurement,
            assertion.electrode_or_roi,
            assertion.paradigm,
            assertion.condition_comparison,
            assertion.population,
            assertion.statistical_context,
        )
    )
    return (
        -qualifier_count,
        -assertion.extraction_confidence,
        len(assertion.evidence_text),
        assertion.evidence_char_start,
        assertion.assertion_id,
    )


def canonicalize_assertions(
    assertions: Iterable[EvidenceAssertion],
    *,
    graph_version: str | None = None,
) -> list[EvidenceAssertion]:
    """Merge assertions by grounded semantic identity, not only assertion_id.

    The semantic key includes Passage, subject, predicate, object, time window,
    ERP/component, measurement, topography, paradigm, condition and other
    qualifiers. Semantically equivalent records with different IDs are merged
    into the richest deterministic representative. Legacy caches that reused one
    ID for multiple semantic keys are migrated to deterministic semantic IDs.
    """

    groups: dict[tuple[str, ...], list[EvidenceAssertion]] = {}
    for assertion in assertions:
        normalized = (
            assertion.model_copy(update={"graph_version": graph_version})
            if graph_version is not None
            else assertion
        )
        key = assertion_semantic_key(normalized)
        groups.setdefault(key, []).append(normalized)

    selected_by_key = {
        key: min(group, key=_assertion_preference)
        for key, group in groups.items()
    }
    selected_id_counts: dict[str, int] = {}
    for selected in selected_by_key.values():
        selected_id_counts[selected.assertion_id] = (
            selected_id_counts.get(selected.assertion_id, 0) + 1
        )

    # Preserve ordinary IDs for compatibility. Only IDs selected by multiple
    # semantic groups are migrated to deterministic semantic IDs.
    assigned_ids = {
        selected.assertion_id
        for selected in selected_by_key.values()
        if selected_id_counts[selected.assertion_id] == 1
    }

    canonical: list[EvidenceAssertion] = []
    for key in sorted(groups):
        group = groups[key]
        selected = selected_by_key[key]
        selected_id = selected.assertion_id
        if selected_id_counts[selected_id] > 1:
            salt = 0
            selected_id = _semantic_assertion_id(key)
            while selected_id in assigned_ids:
                salt += 1
                selected_id = _semantic_assertion_id(key, salt=salt)
        assigned_ids.add(selected_id)
        entity_ids = sorted(
            {
                entity_id
                for assertion in group
                for entity_id in assertion.entity_ids
            }
            | {
                binding.entity_id
                for assertion in group
                for binding in assertion.bindings
            }
        )
        warning_values = sorted(
            {
                warning
                for assertion in group
                for warning in assertion.validation_warnings
            }
        )
        binding_by_key: dict[tuple[Any, ...], AssertionBinding] = {}
        for assertion in group:
            for binding in assertion.bindings or []:
                rebound = binding.model_copy(update={"assertion_id": selected_id})
                binding_key = (
                    rebound.entity_id,
                    rebound.role.value,
                    rebound.mention_text,
                    rebound.mention_start,
                    rebound.mention_end,
                )
                previous = binding_by_key.get(binding_key)
                if previous is None or rebound.binding_confidence > previous.binding_confidence:
                    binding_by_key[binding_key] = rebound
        updates: dict[str, Any] = {
            "assertion_id": selected_id,
            "entity_ids": entity_ids,
            "bindings": [
                binding_by_key[item]
                for item in sorted(
                    binding_by_key,
                    key=lambda values: tuple(
                        "" if value is None else str(value) for value in values
                    ),
                )
            ],
            "validation_warnings": warning_values,
        }
        if graph_version is not None:
            updates["graph_version"] = graph_version
        canonical.append(selected.model_copy(update=updates))
    return sorted(canonical, key=lambda item: item.assertion_id)


def graph_path_semantic_key(path: GraphPath) -> tuple[str, str, str, tuple[str, ...]]:
    entity_set = tuple(sorted({path.entity_id, *path.related_entity_ids}))
    return (
        path.assertion_id,
        path.passage_id,
        path.predicate or "",
        entity_set,
    )


def deduplicate_graph_paths(paths: Iterable[GraphPath]) -> list[GraphPath]:
    """Collapse equivalent Entity→Assertion→Passage paths before limits apply."""

    best: dict[tuple[str, str, str, tuple[str, ...]], GraphPath] = {}
    for path in paths:
        key = graph_path_semantic_key(path)
        previous = best.get(key)
        preference = (
            path.path_score,
            path.context_match_score,
            path.assertion_confidence or 0.0,
            -(path.depth),
        )
        previous_preference = (
            previous.path_score,
            previous.context_match_score,
            previous.assertion_confidence or 0.0,
            -(previous.depth),
        ) if previous is not None else None
        if previous is None or preference > previous_preference:
            best[key] = path.model_copy(
                update={
                    "related_entity_ids": sorted(set(key[-1]) - {path.entity_id})
                }
            )
    return sorted(
        best.values(),
        key=lambda item: (-item.path_score, item.assertion_id, item.entity_id),
    )


def _source_from_row(row: aiosqlite.Row) -> SourceDocument:
    return SourceDocument.model_validate(
        {
            "source_id": row["source_id"],
            "title": row["title"],
            "document_type": row["document_type"],
            "source_path": row["source_path"],
            "import_mode": row["import_mode"],
            "original_filename": row["original_filename"],
            "zotero_library_type": row["zotero_library_type"],
            "zotero_library_id": row["zotero_library_id"],
            "zotero_item_key": row["zotero_item_key"],
            "zotero_attachment_key": row["zotero_attachment_key"],
            "zotero_collection_key": row["zotero_collection_key"],
            "content_hash": row["content_hash"],
            "doi": row["doi"],
            "canonical_url": row["canonical_url"],
            "version": row["version"],
            "language": row["language"],
            "parser_name": row["parser_name"],
            "parser_version": row["parser_version"],
            "active": bool(row["active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "metadata": json.loads(row["metadata_json"]),
        }
    )


def _passage_from_row(row: aiosqlite.Row) -> Passage:
    keys = set(row.keys())
    return Passage.model_validate(
        {
            "passage_id": row["passage_id"],
            "source_id": row["source_id"],
            "parent_passage_id": row["parent_passage_id"],
            "section_path": json.loads(row["section_path_json"]),
            "section_title": row["section_title"],
            "passage_type": row["passage_type"],
            "text": row["text"],
            "page_start": row["page_start"],
            "page_end": row["page_end"],
            "char_start": row["char_start"],
            "char_end": row["char_end"],
            "token_count": row["token_count"],
            "metadata": json.loads(row["metadata_json"]),
            "content_hash": row["content_hash"],
            "corpus_version": row["corpus_version"] if "corpus_version" in keys else None,
        }
    )


class QdrantPassageStore:
    """HTTP-only Qdrant adapter maintaining one logical production Passage collection."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings

    @property
    def configured(self) -> bool:
        return bool(self.settings.qdrant_url)

    @property
    def learned_sparse_enabled(self) -> bool:
        """Return whether this deployment persists a Qdrant learned-sparse vector."""

        return self.settings.embedding_sparse_enabled

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.qdrant_api_key:
            headers["api-key"] = self.settings.qdrant_api_key.get_secret_value()
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        allow_not_found: bool = False,
    ) -> dict[str, Any]:
        if not self.settings.qdrant_url:
            raise RagError(ErrorCode.QDRANT_UNAVAILABLE, "Qdrant URL is not configured")
        url = f"{self.settings.qdrant_url}{path}"
        last_error: Exception | None = None
        for attempt in range(1, self.settings.qdrant_retries + 1):
            try:
                # Qdrant may run on localhost while the process has HTTP_PROXY,
                # HTTPS_PROXY, or ALL_PROXY configured for external services.
                # Disabling environment proxy inheritance here prevents local
                # Qdrant requests from being routed through a proxy and failing
                # with errors such as 502 Bad Gateway.
                async with httpx.AsyncClient(
                    timeout=self.settings.qdrant_timeout_seconds,
                    trust_env=False,
                ) as client:
                    response = await client.request(
                        method,
                        url,
                        headers=self._headers(),
                        json=payload,
                    )

                if response.status_code == 404:
                    if allow_not_found:
                        return {"status": "not_found"}
                    raise RagError(
                        ErrorCode.QDRANT_UNAVAILABLE,
                        (
                            "Qdrant resource was not found: "
                            f"status={response.status_code}; "
                            f"url={response.request.url}; "
                            f"body={response.text[:1000]}"
                        ),
                        retryable=False,
                    )

                if response.status_code in {401, 403}:
                    raise RagError(
                        ErrorCode.QDRANT_UNAVAILABLE,
                        (
                            "Qdrant authentication failed: "
                            f"status={response.status_code}; "
                            f"url={response.request.url}; "
                            f"body={response.text[:1000]}"
                        ),
                        retryable=False,
                    )

                if (
                    400 <= response.status_code < 500
                    and response.status_code not in {408, 429}
                ):
                    raise RagError(
                        ErrorCode.QDRANT_UNAVAILABLE,
                        (
                            "Qdrant rejected the request: "
                            f"status={response.status_code}; "
                            f"url={response.request.url}; "
                            f"body={response.text[:1000]}"
                        ),
                        retryable=False,
                    )

                response.raise_for_status()

                body = response.json()
                if not isinstance(body, dict):
                    raise ValueError("Qdrant response is not an object")

                return body

            except RagError:
                raise

            except httpx.HTTPStatusError as exc:
                last_error = exc
                response = exc.response
                retryable = response.status_code in {
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                }

                if not retryable:
                    raise RagError(
                        ErrorCode.QDRANT_UNAVAILABLE,
                        (
                            "Qdrant HTTP request failed: "
                            f"status={response.status_code}; "
                            f"url={response.request.url}; "
                            f"body={response.text[:1000]}"
                        ),
                        retryable=False,
                    ) from exc

                if attempt < self.settings.qdrant_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))

            except httpx.RequestError as exc:
                last_error = exc

                if attempt < self.settings.qdrant_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))

            except ValueError as exc:
                last_error = exc
                break

        if isinstance(last_error, httpx.HTTPStatusError):
            response = last_error.response
            detail = (
                "Qdrant request failed after retries: "
                f"status={response.status_code}; "
                f"url={response.request.url}; "
                f"body={response.text[:1000]}"
            )
        elif isinstance(last_error, httpx.RequestError):
            detail = (
                "Qdrant network request failed after retries: "
                f"exception={type(last_error).__name__}; "
                f"url={getattr(last_error.request, 'url', url)}; "
                f"message={last_error}"
            )
        elif last_error is not None:
            detail = (
                "Qdrant response handling failed: "
                f"exception={type(last_error).__name__}; "
                f"url={url}; "
                f"message={last_error}"
            )
        else:
            detail = f"Qdrant request failed after retries: url={url}"

        raise RagError(
            ErrorCode.QDRANT_UNAVAILABLE,
            detail,
            retryable=True,
        ) from last_error

    async def health(self) -> bool:
        if not self.configured:
            return False
        try:
            await self._request("GET", "/collections")
            return True
        except RagError:
            return False

    async def write_preflight(self) -> None:
        """Create, write to, and delete an isolated temporary collection.

        This verifies more than the read-only ``/collections`` health endpoint:
        authentication must permit collection creation, point upsert, and cleanup.
        The production alias is never touched.
        """

        if not self.configured:
            raise RagError(ErrorCode.QDRANT_UNAVAILABLE, "Qdrant URL is not configured")

        suffix = uuid.uuid4().hex[:12]
        collection = f"{self.settings.qdrant_collection}__preflight_{suffix}"
        created = False
        try:
            collection_config: dict[str, Any] = {
                "vectors": {"dense": {"size": 1, "distance": "Cosine"}},
            }
            if self.learned_sparse_enabled:
                collection_config["sparse_vectors"] = {"sparse": {}}
            await self._request(
                "PUT",
                f"/collections/{collection}",
                payload=collection_config,
            )
            created = True
            vector_payload: dict[str, Any] = {"dense": [1.0]}
            if self.learned_sparse_enabled:
                vector_payload["sparse"] = {"indices": [1], "values": [1.0]}
            await self._request(
                "PUT",
                f"/collections/{collection}/points?wait=true",
                payload={
                    "points": [
                        {
                            "id": str(uuid.uuid4()),
                            "vector": vector_payload,
                            "payload": {"preflight": True},
                        }
                    ]
                },
            )
        finally:
            if created:
                await self._request(
                    "DELETE",
                    f"/collections/{collection}",
                    allow_not_found=True,
                )

    async def list_collections(self) -> list[str]:
        body = await self._request("GET", "/collections")
        collections = (body.get("result") or {}).get("collections", [])
        return [str(item.get("name")) for item in collections if isinstance(item, dict)]

    async def current_physical_collection(self) -> str | None:
        body = await self._request("GET", "/aliases")
        aliases = (body.get("result") or {}).get("aliases", [])
        for item in aliases:
            if isinstance(item, dict) and item.get("alias_name") == self.settings.qdrant_collection:
                return str(item.get("collection_name"))
        collections = await self.list_collections()
        if self.settings.qdrant_collection in collections:
            return self.settings.qdrant_collection
        return None

    async def collection_exists(self, collection: str) -> bool:
        return collection in await self.list_collections()

    async def create_version_collection(
        self,
        version: str,
        dimension: int,
        *,
        reuse_existing: bool = False,
    ) -> str:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", version)
        collection = f"{self.settings.qdrant_collection}__v_{safe}"
        existing = await self.list_collections()
        if collection in existing:
            if reuse_existing:
                return collection
            await self._request(
                "DELETE",
                f"/collections/{collection}",
                allow_not_found=True,
            )
        collection_config: dict[str, Any] = {
            "vectors": {"dense": {"size": dimension, "distance": "Cosine"}},
        }
        if self.learned_sparse_enabled:
            collection_config["sparse_vectors"] = {"sparse": {}}
        await self._request(
            "PUT",
            f"/collections/{collection}",
            payload=collection_config,
        )
        return collection

    async def upsert(
        self,
        collection: str,
        passages: Sequence[Passage],
        vectors: Sequence[list[float]],
        source_by_id: dict[str, SourceDocument],
        *,
        sparse_vectors: Sequence[SparseEmbedding] | None = None,
        batch_size: int | None = None,
        start_offset: int = 0,
        progress_callback: Callable[[int, int], Awaitable[None] | None] | None = None,
    ) -> int:
        if len(passages) != len(vectors):
            raise RagError(ErrorCode.EMBEDDING_DIMENSION_MISMATCH, "vector count mismatch")
        if sparse_vectors is not None and len(passages) != len(sparse_vectors):
            raise RagError(ErrorCode.EMBEDDING_DIMENSION_MISMATCH, "sparse vector count mismatch")
        resolved_batch_size = batch_size or self.settings.qdrant_upsert_batch_size
        total = len(passages)
        completed = min(max(0, start_offset), total)
        for offset in range(completed, total, resolved_batch_size):
            points: list[dict[str, Any]] = []
            passage_batch = passages[offset : offset + resolved_batch_size]
            dense_batch = vectors[offset : offset + resolved_batch_size]
            sparse_batch = (
                sparse_vectors[offset : offset + resolved_batch_size]
                if sparse_vectors is not None
                else [None for _ in passage_batch]
            )
            for passage, vector, sparse_vector in zip(
                passage_batch,
                dense_batch,
                sparse_batch,
                strict=True,
            ):
                source = source_by_id[passage.source_id]
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, passage.passage_id))
                vector_payload: dict[str, Any] = {"dense": vector}
                if sparse_vector is not None:
                    vector_payload["sparse"] = {
                        "indices": sparse_vector.indices,
                        "values": sparse_vector.values,
                    }
                points.append(
                    {
                        "id": point_id,
                        "vector": vector_payload,
                        "payload": {
                            "passage_id": passage.passage_id,
                            "source_id": passage.source_id,
                            "document_type": source.document_type.value,
                            "language": source.language,
                            "section_title": passage.section_title,
                        },
                    }
                )
            await self._request(
                "PUT",
                f"/collections/{collection}/points?wait=true",
                payload={"points": points},
            )
            completed = offset + len(points)
            if progress_callback is not None:
                result = progress_callback(completed, total)
                if inspect.isawaitable(result):
                    await result
        return completed

    async def activate(self, collection: str) -> str | None:
        previous = await self.current_physical_collection()
        actions: list[dict[str, Any]] = []
        if previous is not None:
            actions.append({"delete_alias": {"alias_name": self.settings.qdrant_collection}})
        actions.append(
            {
                "create_alias": {
                    "collection_name": collection,
                    "alias_name": self.settings.qdrant_collection,
                }
            }
        )
        await self._request("POST", "/collections/aliases", payload={"actions": actions})
        return previous

    async def rollback_alias(self, previous: str | None, current: str) -> None:
        actions: list[dict[str, Any]] = [
            {"delete_alias": {"alias_name": self.settings.qdrant_collection}}
        ]
        if previous:
            actions.append(
                {
                    "create_alias": {
                        "collection_name": previous,
                        "alias_name": self.settings.qdrant_collection,
                    }
                }
            )
        try:
            await self._request("POST", "/collections/aliases", payload={"actions": actions})
            await self._request(
                "DELETE",
                f"/collections/{current}",
                allow_not_found=True,
            )
        except RagError:
            return

    async def cleanup_old_versions(self, active: str) -> list[str]:
        warnings: list[str] = []
        prefix = f"{self.settings.qdrant_collection}__v_"
        for collection in await self.list_collections():
            if collection.startswith(prefix) and collection != active:
                try:
                    await self._request(
                        "DELETE",
                        f"/collections/{collection}",
                        allow_not_found=True,
                    )
                except RagError:
                    warnings.append(f"STALE_QDRANT_COLLECTION:{collection}")
        return warnings

    async def delete_collection(self, collection: str) -> None:
        await self._request(
            "DELETE",
            f"/collections/{collection}",
            allow_not_found=True,
        )

    async def search(
        self,
        vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[tuple[str, float]]:
        conditions: list[dict[str, Any]] = []
        if filters:
            if filters.document_types:
                conditions.append(
                    {
                        "key": "document_type",
                        "match": {"any": [item.value for item in filters.document_types]},
                    }
                )
            if filters.languages:
                conditions.append({"key": "language", "match": {"any": filters.languages}})
            if filters.source_ids:
                conditions.append({"key": "source_id", "match": {"any": filters.source_ids}})
            if filters.section_titles:
                conditions.append(
                    {"key": "section_title", "match": {"any": filters.section_titles}}
                )
        payload: dict[str, Any] = {
            "vector": {"name": "dense", "vector": vector},
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        }
        if conditions:
            payload["filter"] = {"must": conditions}
        body = await self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection}/points/search",
            payload=payload,
        )
        result = body.get("result", [])
        rows: list[tuple[str, float]] = []
        for item in result if isinstance(result, list) else []:
            if not isinstance(item, dict):
                continue
            point_payload = item.get("payload") or {}
            passage_id = point_payload.get("passage_id")
            if passage_id:
                rows.append((str(passage_id), float(item.get("score", 0.0))))
        return rows

    async def dense_search(
        self,
        vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[tuple[str, float]]:
        return await self.search(vector, limit, filters)

    async def bge_sparse_search(
        self,
        vector: SparseEmbedding,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[tuple[str, float]]:
        if not vector.indices:
            return []
        conditions: list[dict[str, Any]] = []
        if filters:
            if filters.document_types:
                conditions.append({
                    "key": "document_type",
                    "match": {"any": [item.value for item in filters.document_types]},
                })
            if filters.languages:
                conditions.append({"key": "language", "match": {"any": filters.languages}})
            if filters.source_ids:
                conditions.append({"key": "source_id", "match": {"any": filters.source_ids}})
            if filters.section_titles:
                conditions.append({
                    "key": "section_title",
                    "match": {"any": filters.section_titles},
                })
        payload: dict[str, Any] = {
            "vector": {
                "name": "sparse",
                "vector": {"indices": vector.indices, "values": vector.values},
            },
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        }
        if conditions:
            payload["filter"] = {"must": conditions}
        body = await self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection}/points/search",
            payload=payload,
        )
        result = body.get("result", [])
        rows: list[tuple[str, float]] = []
        for item in result if isinstance(result, list) else []:
            if not isinstance(item, dict):
                continue
            point_payload = item.get("payload") or {}
            passage_id = point_payload.get("passage_id")
            if passage_id:
                rows.append((str(passage_id), float(item.get("score", 0.0))))
        return rows


class RagRepository:
    """Single repository boundary for SQLite, FTS5, graph data, and Qdrant."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self.sqlite_path = settings.resolved_sqlite_path
        self.qdrant = QdrantPassageStore(settings)
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            self.settings.ensure_directories()
            try:
                async with aiosqlite.connect(self.sqlite_path) as connection:
                    await connection.executescript(_SCHEMA)
                    # Online migration for databases created before assertion
                    # provenance became first-class queryable metadata.
                    cursor = await connection.execute("PRAGMA table_info(assertions)")
                    existing_columns = {str(row[1]) for row in await cursor.fetchall()}
                    migrations = {
                        "extraction_method": "TEXT NOT NULL DEFAULT 'rule'",
                        "extraction_backend": "TEXT NOT NULL DEFAULT 'multi-sentence-rule-extractor'",
                        "rule_version": "TEXT",
                        "prompt_version": "TEXT",
                        "supplement_reason": "TEXT",
                    }
                    for column, definition in migrations.items():
                        if column not in existing_columns:
                            await connection.execute(
                                f"ALTER TABLE assertions ADD COLUMN {column} {definition}"
                            )
                    await connection.commit()
            except aiosqlite.Error as exc:
                raise RagError(
                    ErrorCode.FTS_UNAVAILABLE,
                    "unable to initialize SQLite/FTS5",
                ) from exc
            self._initialized = True

    async def _connect(self) -> aiosqlite.Connection:
        await self.initialize()
        connection = await aiosqlite.connect(self.sqlite_path)
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA foreign_keys = ON")
        await connection.execute("PRAGMA busy_timeout = 60000")

        return connection


    async def get_meta(self, key: str) -> str | None:
        connection = await self._connect()
        try:
            cursor = await connection.execute("SELECT value FROM rag_meta WHERE key = ?", (key,))
            row = await cursor.fetchone()
            return str(row["value"]) if row else None
        finally:
            await connection.close()

    async def set_meta(self, values: dict[str, str]) -> None:
        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.executemany(
                "INSERT INTO rag_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                list(values.items()),
            )
            await connection.commit()
        except aiosqlite.Error as exc:
            await connection.rollback()
            raise RagError(ErrorCode.FTS_UNAVAILABLE, "unable to update RAG metadata") from exc
        finally:
            await connection.close()

    async def get_source(self, source_id: str) -> SourceDocument | None:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "SELECT * FROM sources WHERE source_id = ?",
                (source_id,),
            )
            row = await cursor.fetchone()
            return _source_from_row(row) if row else None
        finally:
            await connection.close()

    async def find_sources_by_content_hash(self, content_hash: str) -> list[SourceDocument]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "SELECT * FROM sources WHERE content_hash = ? ORDER BY source_id", (content_hash,)
            )
            return [_source_from_row(row) for row in await cursor.fetchall()]
        finally:
            await connection.close()

    async def upsert_imported_document(
        self,
        source: SourceDocument,
        passages: Sequence[Passage],
    ) -> str:
        """Atomically register one parsed source and its passages, without publishing indexes."""

        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            cursor = await connection.execute(
                "SELECT content_hash, version FROM sources WHERE source_id = ?", (source.source_id,)
            )
            existing = await cursor.fetchone()
            status = "updated" if existing else "success"
            await connection.execute(
                """
                INSERT INTO sources(
                    source_id, title, document_type, source_path, import_mode, original_filename,
                    zotero_library_type, zotero_library_id, zotero_item_key,
                    zotero_attachment_key, zotero_collection_key, content_hash, doi,
                    canonical_url, version, language, parser_name, parser_version, active,
                    created_at, updated_at, metadata_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(source_id) DO UPDATE SET
                    title=excluded.title,
                    document_type=excluded.document_type,
                    source_path=excluded.source_path,
                    import_mode=excluded.import_mode,
                    original_filename=excluded.original_filename,
                    zotero_library_type=excluded.zotero_library_type,
                    zotero_library_id=excluded.zotero_library_id,
                    zotero_item_key=excluded.zotero_item_key,
                    zotero_attachment_key=excluded.zotero_attachment_key,
                    zotero_collection_key=excluded.zotero_collection_key,
                    content_hash=excluded.content_hash,
                    doi=excluded.doi,
                    canonical_url=excluded.canonical_url,
                    version=excluded.version,
                    language=excluded.language,
                    parser_name=excluded.parser_name,
                    parser_version=excluded.parser_version,
                    active=1,
                    updated_at=excluded.updated_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    source.source_id,
                    source.title,
                    source.document_type.value,
                    source.source_path,
                    source.import_mode.value,
                    source.original_filename,
                    source.zotero_library_type,
                    source.zotero_library_id,
                    source.zotero_item_key,
                    source.zotero_attachment_key,
                    source.zotero_collection_key,
                    source.content_hash,
                    source.doi,
                    source.canonical_url,
                    source.version,
                    source.language,
                    source.parser_name,
                    source.parser_version,
                    int(source.active),
                    source.created_at.isoformat(),
                    source.updated_at.isoformat(),
                    _dump(source.metadata),
                ),
            )
            await connection.execute(
                "DELETE FROM passages WHERE source_id = ?",
                (source.source_id,),
            )
            await connection.executemany(
                """
                INSERT INTO passages(
                    passage_id, source_id, parent_passage_id, section_path_json, section_title,
                    passage_type, text, page_start, page_end, char_start, char_end, token_count,
                    metadata_json, content_hash
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        passage.passage_id,
                        passage.source_id,
                        passage.parent_passage_id,
                        _dump(passage.section_path),
                        passage.section_title,
                        passage.passage_type.value,
                        passage.text,
                        passage.page_start,
                        passage.page_end,
                        passage.char_start,
                        passage.char_end,
                        passage.token_count,
                        _dump(passage.metadata),
                        passage.content_hash,
                    )
                    for passage in passages
                ],
            )
            await connection.commit()
            return status
        except aiosqlite.Error as exc:
            await connection.rollback()
            raise RagError(ErrorCode.FTS_UNAVAILABLE, "document registration failed") from exc
        finally:
            await connection.close()

    async def deactivate_zotero_attachment_except(
        self,
        attachment_key: str,
        keep_source_id: str,
    ) -> int:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "UPDATE sources SET active = 0 "
                "WHERE zotero_attachment_key = ? AND source_id <> ? AND active = 1",
                (attachment_key, keep_source_id),
            )
            await connection.commit()
            return int(cursor.rowcount)
        finally:
            await connection.close()

    async def mark_zotero_missing_inactive(
        self,
        library_type: str,
        library_id: str,
        collection_key: str | None,
        active_attachment_keys: set[str],
    ) -> int:
        connection = await self._connect()
        try:
            clauses = [
                "zotero_library_type = ?",
                "zotero_library_id = ?",
                "import_mode = 'zotero_pdf'",
            ]
            params: list[Any] = [library_type, library_id]
            if collection_key:
                clauses.append("zotero_collection_key = ?")
                params.append(collection_key)
            cursor = await connection.execute(
                "SELECT source_id, zotero_attachment_key FROM sources WHERE "
                + " AND ".join(clauses),
                params,
            )
            to_disable = [
                row["source_id"]
                for row in await cursor.fetchall()
                if row["zotero_attachment_key"] not in active_attachment_keys
            ]
            if to_disable:
                placeholders = ",".join("?" for _ in to_disable)
                await connection.execute(
                    f"UPDATE sources SET active = 0 WHERE source_id IN ({placeholders})",
                    to_disable,
                )
                await connection.commit()
            return len(to_disable)
        finally:
            await connection.close()

    async def list_active_sources(self) -> list[SourceDocument]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "SELECT * FROM sources WHERE active = 1 ORDER BY source_id"
            )
            return [_source_from_row(row) for row in await cursor.fetchall()]
        finally:
            await connection.close()

    async def list_active_passages(self) -> list[Passage]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                """
                SELECT p.* FROM passages p
                JOIN sources s ON s.source_id = p.source_id
                WHERE s.active = 1
                ORDER BY p.source_id, p.char_start, p.passage_id
                """
            )
            return [_passage_from_row(row) for row in await cursor.fetchall()]
        finally:
            await connection.close()

    async def stage_build(
        self,
        *,
        corpus_version: str,
        graph_version: str,
        passages: Sequence[Passage],
        sources: dict[str, SourceDocument],
        entities_by_passage: dict[str, list[Entity]],
        assertions: Sequence[EvidenceAssertion],
    ) -> tuple[int, int]:
        """
        Transactionally stage a complete SQLite corpus and graph version.

        Before writing, this method:

        - de-duplicates Passages by passage_id;
        - merges repeated entities in the same Passage;
        - merges duplicate entity mentions;
        - merges duplicate Assertions that belong to the same Passage;
        - reports the exact validation or SQLite stage on failure.
        """

        current_stage = "validate_input"
        connection: Any | None = None

        try:
            # ==============================================================
            # 1. Validate and de-duplicate Passages
            # ==============================================================

            current_stage = "validate_passages"

            passage_by_id: dict[str, Passage] = {}

            for passage in passages:
                if passage.source_id not in sources:
                    raise ValueError(
                        "Passage references an unknown source: "
                        f"passage_id={passage.passage_id!r}; "
                        f"source_id={passage.source_id!r}"
                    )

                existing = passage_by_id.get(passage.passage_id)

                if existing is None:
                    passage_by_id[passage.passage_id] = passage
                    continue

                same_passage = (
                    existing.source_id == passage.source_id
                    and existing.content_hash == passage.content_hash
                    and existing.char_start == passage.char_start
                    and existing.char_end == passage.char_end
                )

                if not same_passage:
                    raise ValueError(
                        "Conflicting duplicate passage_id: "
                        f"passage_id={passage.passage_id!r}; "
                        f"first_source_id={existing.source_id!r}; "
                        f"second_source_id={passage.source_id!r}; "
                        f"first_content_hash={existing.content_hash!r}; "
                        f"second_content_hash={passage.content_hash!r}"
                    )

            deduplicated_passages = [
                passage_by_id[passage_id]
                for passage_id in sorted(passage_by_id)
            ]

            valid_passage_ids = set(passage_by_id)

            # ==============================================================
            # 2. Merge Entities and Passage-Entity relations
            # ==============================================================

            current_stage = "merge_entities"

            unique_entities: dict[str, Entity] = {}

            # key: (passage_id, entity_id)
            # value: canonical mention JSON -> mention data
            mention_maps: dict[
                tuple[str, str],
                dict[str, dict[str, Any]],
            ] = {}

            for passage_id, passage_entities in entities_by_passage.items():
                if passage_id not in valid_passage_ids:
                    raise ValueError(
                        "entities_by_passage references an unknown Passage: "
                        f"passage_id={passage_id!r}"
                    )

                for entity in passage_entities:
                    existing_entity = unique_entities.get(entity.entity_id)

                    if existing_entity is None:
                        unique_entities[entity.entity_id] = entity

                    else:
                        existing_type = existing_entity.entity_type.value
                        incoming_type = entity.entity_type.value

                        # The same entity_id must not represent different types.
                        if existing_type != incoming_type:
                            raise ValueError(
                                "The same entity_id has conflicting types: "
                                f"entity_id={entity.entity_id!r}; "
                                f"first_type={existing_type!r}; "
                                f"second_type={incoming_type!r}; "
                                f"first_name="
                                f"{existing_entity.canonical_name!r}; "
                                f"second_name={entity.canonical_name!r}"
                            )

                        # Canonical-name differences are allowed. Keep both
                        # spellings as aliases and retain the higher-confidence
                        # Entity as the base object.
                        merged_aliases = {
                            str(alias).strip()
                            for alias in (
                                list(existing_entity.aliases)
                                + list(entity.aliases)
                                + [
                                    existing_entity.canonical_name,
                                    entity.canonical_name,
                                ]
                            )
                            if str(alias).strip()
                        }

                        if (
                            entity.normalization_confidence
                            > existing_entity.normalization_confidence
                        ):
                            selected_entity = entity
                        else:
                            selected_entity = existing_entity

                        unique_entities[entity.entity_id] = (
                            selected_entity.model_copy(
                                update={
                                    "aliases": sorted(
                                        merged_aliases,
                                        key=str.casefold,
                                    )
                                }
                            )
                        )

                    relation_key = (
                        passage_id,
                        entity.entity_id,
                    )

                    mention_map = mention_maps.setdefault(
                        relation_key,
                        {},
                    )

                    for mention in entity.source_mentions:
                        mention_data = mention.model_dump(mode="json")

                        canonical_mention = json.dumps(
                            mention_data,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                            default=str,
                        )

                        mention_map[canonical_mention] = mention_data

            passage_entity_rows: list[
                tuple[str, str, str, str]
            ] = []

            for relation_key in sorted(mention_maps):
                passage_id, entity_id = relation_key
                mention_map = mention_maps[relation_key]

                merged_mentions = [
                    mention_map[key]
                    for key in sorted(mention_map)
                ]

                passage_entity_rows.append(
                    (
                        passage_id,
                        entity_id,
                        graph_version,
                        _dump(merged_mentions),
                    )
                )

            # ==============================================================
            # 3. Validate and merge duplicate Assertions
            # ==============================================================

            current_stage = "validate_assertions"

            for assertion in assertions:
                if assertion.source_id not in sources:
                    raise ValueError(
                        "Assertion references an unknown source: "
                        f"assertion_id={assertion.assertion_id!r}; "
                        f"source_id={assertion.source_id!r}"
                    )

                passage = passage_by_id.get(assertion.passage_id)

                if passage is None:
                    raise ValueError(
                        "Assertion references an unknown Passage: "
                        f"assertion_id={assertion.assertion_id!r}; "
                        f"passage_id={assertion.passage_id!r}"
                    )

                if passage.source_id != assertion.source_id:
                    raise ValueError(
                        "Assertion source does not match Passage source: "
                        f"assertion_id={assertion.assertion_id!r}; "
                        f"assertion_source_id={assertion.source_id!r}; "
                        f"passage_source_id={passage.source_id!r}; "
                        f"passage_id={assertion.passage_id!r}"
                    )

            current_stage = "merge_assertions"
            deduplicated_assertions = canonicalize_assertions(
                assertions,
                graph_version=graph_version,
            )

            # ==============================================================
            # 4. Prepare assertion relation rows
            # ==============================================================

            current_stage = "prepare_assertion_relations"

            assertion_entity_row_map: dict[
                tuple[str, str, str, str],
                tuple[str, str, str, str],
            ] = {}

            assertion_binding_row_map: dict[
                tuple[Any, ...],
                tuple[Any, ...],
            ] = {}

            for assertion in deduplicated_assertions:
                bindings = assertion.bindings or [
                    AssertionBinding(
                        assertion_id=assertion.assertion_id,
                        entity_id=entity_id,
                        role=AssertionRole.SUPPORTING_ENTITY,
                        binding_confidence=1.0,
                    )
                    for entity_id in assertion.entity_ids
                ]

                for binding in bindings:
                    assertion_entity_row = (
                        assertion.assertion_id,
                        binding.entity_id,
                        graph_version,
                        binding.role.value,
                    )

                    assertion_entity_row_map[
                        assertion_entity_row
                    ] = assertion_entity_row

                    assertion_binding_key = (
                        assertion.assertion_id,
                        binding.entity_id,
                        graph_version,
                        binding.role.value,
                        binding.mention_text,
                        binding.mention_start,
                        binding.mention_end,
                    )

                    assertion_binding_row = (
                        assertion.assertion_id,
                        binding.entity_id,
                        graph_version,
                        binding.role.value,
                        binding.mention_text,
                        binding.mention_start,
                        binding.mention_end,
                        binding.binding_confidence,
                    )

                    previous_row = assertion_binding_row_map.get(
                        assertion_binding_key
                    )

                    if (
                        previous_row is None
                        or float(assertion_binding_row[-1])
                        > float(previous_row[-1])
                    ):
                        assertion_binding_row_map[
                            assertion_binding_key
                        ] = assertion_binding_row

            assertion_entity_rows = list(
                assertion_entity_row_map.values()
            )

            assertion_binding_rows = list(
                assertion_binding_row_map.values()
            )

            # ==============================================================
            # 5. Open SQLite transaction
            # ==============================================================

            current_stage = "open_connection"
            connection = await self._connect()

            current_stage = "begin_transaction"
            await connection.execute("BEGIN IMMEDIATE")

            current_stage = "delete_existing_fts"
            await connection.execute(
                """
                DELETE FROM fts_passages
                WHERE corpus_version = ?
                """,
                (corpus_version,),
            )

            current_stage = "delete_existing_passage_versions"
            await connection.execute(
                """
                DELETE FROM passage_versions
                WHERE corpus_version = ?
                """,
                (corpus_version,),
            )

            current_stage = "delete_existing_assertion_bindings"
            await connection.execute(
                """
                DELETE FROM assertion_bindings
                WHERE graph_version = ?
                """,
                (graph_version,),
            )

            current_stage = "delete_existing_assertion_entities"
            await connection.execute(
                """
                DELETE FROM assertion_entities
                WHERE graph_version = ?
                """,
                (graph_version,),
            )

            current_stage = "delete_existing_assertions"
            await connection.execute(
                """
                DELETE FROM assertions
                WHERE graph_version = ?
                """,
                (graph_version,),
            )

            current_stage = "delete_existing_passage_entities"
            await connection.execute(
                """
                DELETE FROM passage_entities
                WHERE graph_version = ?
                """,
                (graph_version,),
            )

            current_stage = "delete_existing_entities"
            await connection.execute(
                """
                DELETE FROM entities
                WHERE graph_version = ?
                """,
                (graph_version,),
            )

            # ==============================================================
            # 6. Insert corpus rows
            # ==============================================================

            current_stage = "insert_passage_versions"
            await connection.executemany(
                """
                INSERT INTO passage_versions(
                    passage_id,
                    corpus_version
                )
                VALUES(?, ?)
                """,
                [
                    (
                        passage.passage_id,
                        corpus_version,
                    )
                    for passage in deduplicated_passages
                ],
            )

            current_stage = "insert_fts_passages"
            await connection.executemany(
                """
                INSERT INTO fts_passages(
                    passage_id,
                    corpus_version,
                    source_id,
                    title,
                    section_title,
                    text,
                    document_type,
                    language
                )
                VALUES(?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        passage.passage_id,
                        corpus_version,
                        passage.source_id,
                        sources[passage.source_id].title,
                        passage.section_title or "",
                        passage.text,
                        sources[
                            passage.source_id
                        ].document_type.value,
                        sources[passage.source_id].language,
                    )
                    for passage in deduplicated_passages
                ],
            )

            # ==============================================================
            # 7. Insert graph rows
            # ==============================================================

            current_stage = "insert_entities"
            await connection.executemany(
                """
                INSERT INTO entities(
                    entity_id,
                    graph_version,
                    entity_type,
                    canonical_name,
                    aliases_json,
                    normalization_confidence
                )
                VALUES(?,?,?,?,?,?)
                """,
                [
                    (
                        entity.entity_id,
                        graph_version,
                        entity.entity_type.value,
                        entity.canonical_name,
                        _dump(entity.aliases),
                        entity.normalization_confidence,
                    )
                    for entity in unique_entities.values()
                ],
            )

            current_stage = "insert_passage_entities"
            await connection.executemany(
                """
                INSERT INTO passage_entities(
                    passage_id,
                    entity_id,
                    graph_version,
                    mentions_json
                )
                VALUES(?,?,?,?)
                """,
                passage_entity_rows,
            )

            current_stage = "insert_assertions"
            await connection.executemany(
                """
                INSERT INTO assertions(
                    assertion_id,
                    graph_version,
                    source_id,
                    passage_id,
                    extraction_method,
                    extraction_backend,
                    rule_version,
                    prompt_version,
                    supplement_reason,
                    data_json
                )
                VALUES(?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        assertion.assertion_id,
                        graph_version,
                        assertion.source_id,
                        assertion.passage_id,
                        assertion.extraction_method,
                        assertion.extraction_backend,
                        assertion.rule_version,
                        assertion.prompt_version,
                        assertion.supplement_reason,
                        _dump(
                            assertion.model_copy(
                                update={
                                    "graph_version": graph_version
                                }
                            ).model_dump(mode="json")
                        ),
                    )
                    for assertion in deduplicated_assertions
                ],
            )

            current_stage = "insert_assertion_entities"
            await connection.executemany(
                """
                INSERT OR IGNORE INTO assertion_entities(
                    assertion_id,
                    entity_id,
                    graph_version,
                    role
                )
                VALUES(?,?,?,?)
                """,
                assertion_entity_rows,
            )

            current_stage = "insert_assertion_bindings"
            await connection.executemany(
                """
                INSERT OR IGNORE INTO assertion_bindings(
                    assertion_id,
                    entity_id,
                    graph_version,
                    role,
                    mention_text,
                    mention_start,
                    mention_end,
                    binding_confidence
                )
                VALUES(?,?,?,?,?,?,?,?)
                """,
                assertion_binding_rows,
            )

            current_stage = "commit"
            await connection.commit()

            return (
                len(deduplicated_passages),
                len(deduplicated_assertions),
            )

        except RagError:
            raise

        except aiosqlite.Error as exc:
            if connection is not None:
                try:
                    await connection.rollback()
                except Exception:
                    pass

            sqlite_error_name = getattr(
                exc,
                "sqlite_errorname",
                None,
            )

            sqlite_error_code = getattr(
                exc,
                "sqlite_errorcode",
                None,
            )

            details = [
                f"stage={current_stage}",
                f"exception={type(exc).__name__}",
                f"message={exc}",
            ]

            if sqlite_error_name is not None:
                details.append(
                    f"sqlite_errorname={sqlite_error_name}"
                )

            if sqlite_error_code is not None:
                details.append(
                    f"sqlite_errorcode={sqlite_error_code}"
                )

            raise RagError(
                ErrorCode.FTS_UNAVAILABLE,
                "staging SQLite build failed: "
                + "; ".join(details),
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            if connection is not None:
                try:
                    await connection.rollback()
                except Exception:
                    pass

            raise RagError(
                ErrorCode.BUILD_GATE_FAILED,
                (
                    "staging input validation failed: "
                    f"stage={current_stage}; "
                    f"exception={type(exc).__name__}; "
                    f"message={exc}"
                ),
            ) from exc

        except Exception as exc:
            if connection is not None:
                try:
                    await connection.rollback()
                except Exception:
                    pass

            raise RagError(
                ErrorCode.BUILD_GATE_FAILED,
                (
                    "unexpected staging failure: "
                    f"stage={current_stage}; "
                    f"exception={type(exc).__name__}; "
                    f"message={exc}"
                ),
            ) from exc

        finally:
            if connection is not None:
                await connection.close()


    async def stage_graph(
        self,
        *,
        graph_version: str,
        passages: Sequence[Passage],
        sources: dict[str, SourceDocument],
        entities_by_passage: dict[str, list[Entity]],
        assertions: Sequence[EvidenceAssertion],
    ) -> int:
        """Stage graph tables only; FTS, Passage versions and Qdrant are untouched."""

        passage_by_id = {passage.passage_id: passage for passage in passages}
        if len(passage_by_id) != len(passages):
            raise RagError(ErrorCode.BUILD_GATE_FAILED, "duplicate passage_id in graph rebuild")
        for passage in passages:
            if passage.source_id not in sources:
                raise RagError(ErrorCode.BUILD_GATE_FAILED, "graph rebuild passage source missing")

        unique_entities: dict[str, Entity] = {}
        mention_maps: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for passage_id, entities in entities_by_passage.items():
            if passage_id not in passage_by_id:
                raise RagError(
                    ErrorCode.BUILD_GATE_FAILED,
                    "graph entity references unknown passage",
                )
            for entity in entities:
                previous = unique_entities.get(entity.entity_id)
                if previous is None:
                    unique_entities[entity.entity_id] = entity
                elif previous.entity_type != entity.entity_type:
                    raise RagError(ErrorCode.BUILD_GATE_FAILED, "graph entity type collision")
                else:
                    aliases = sorted(
                        {
                            *previous.aliases,
                            *entity.aliases,
                            previous.canonical_name,
                            entity.canonical_name,
                        },
                        key=str.casefold,
                    )
                    selected = (
                        entity
                        if entity.normalization_confidence > previous.normalization_confidence
                        else previous
                    )
                    unique_entities[entity.entity_id] = selected.model_copy(
                        update={"aliases": aliases}
                    )
                relation = mention_maps.setdefault((passage_id, entity.entity_id), {})
                for mention in entity.source_mentions:
                    data = mention.model_dump(mode="json")
                    relation[_dump(data)] = data

        for assertion in assertions:
            passage = passage_by_id.get(assertion.passage_id)
            if passage is None or passage.source_id != assertion.source_id:
                raise RagError(
                    ErrorCode.BUILD_GATE_FAILED,
                    "graph assertion references inconsistent passage/source",
                )
        canonical = canonicalize_assertions(assertions, graph_version=graph_version)
        assertion_entity_rows: set[tuple[str, str, str, str]] = set()
        binding_rows: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        for assertion in canonical:
            bindings = assertion.bindings or [
                AssertionBinding(
                    assertion_id=assertion.assertion_id,
                    entity_id=entity_id,
                    role=AssertionRole.SUPPORTING_ENTITY,
                    binding_confidence=1.0,
                )
                for entity_id in assertion.entity_ids
            ]
            for binding in bindings:
                assertion_entity_rows.add(
                    (
                        assertion.assertion_id,
                        binding.entity_id,
                        graph_version,
                        binding.role.value,
                    )
                )
                key = (
                    assertion.assertion_id,
                    binding.entity_id,
                    graph_version,
                    binding.role.value,
                    binding.mention_text,
                    binding.mention_start,
                    binding.mention_end,
                )
                row = (*key, binding.binding_confidence)
                previous = binding_rows.get(key)
                if previous is None or float(row[-1]) > float(previous[-1]):
                    binding_rows[key] = row

        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            for table in (
                "assertion_bindings",
                "assertion_entities",
                "assertions",
                "passage_entities",
                "entities",
            ):
                await connection.execute(
                    f"DELETE FROM {table} WHERE graph_version = ?",
                    (graph_version,),
                )
            await connection.executemany(
                """
                INSERT INTO entities(entity_id, graph_version, entity_type, canonical_name,
                    aliases_json, normalization_confidence)
                VALUES(?,?,?,?,?,?)
                """,
                [
                    (
                        entity.entity_id,
                        graph_version,
                        entity.entity_type.value,
                        entity.canonical_name,
                        _dump(entity.aliases),
                        entity.normalization_confidence,
                    )
                    for entity in unique_entities.values()
                ],
            )
            await connection.executemany(
                """
                INSERT INTO passage_entities(passage_id, entity_id, graph_version, mentions_json)
                VALUES(?,?,?,?)
                """,
                [
                    (passage_id, entity_id, graph_version, _dump(list(values.values())))
                    for (passage_id, entity_id), values in sorted(mention_maps.items())
                ],
            )
            await connection.executemany(
                """
                INSERT INTO assertions(
                    assertion_id, graph_version, source_id, passage_id,
                    extraction_method, extraction_backend, rule_version,
                    prompt_version, supplement_reason, data_json
                )
                VALUES(?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        assertion.assertion_id,
                        graph_version,
                        assertion.source_id,
                        assertion.passage_id,
                        assertion.extraction_method,
                        assertion.extraction_backend,
                        assertion.rule_version,
                        assertion.prompt_version,
                        assertion.supplement_reason,
                        _dump(assertion.model_dump(mode="json")),
                    )
                    for assertion in canonical
                ],
            )
            await connection.executemany(
                """
                INSERT OR IGNORE INTO assertion_entities(assertion_id, entity_id, graph_version, role)
                VALUES(?,?,?,?)
                """,
                sorted(assertion_entity_rows),
            )
            await connection.executemany(
                """
                INSERT OR IGNORE INTO assertion_bindings(assertion_id, entity_id, graph_version,
                    role, mention_text, mention_start, mention_end, binding_confidence)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                list(binding_rows.values()),
            )
            await connection.commit()
            return len(canonical)
        except Exception as exc:
            await connection.rollback()
            if isinstance(exc, RagError):
                raise
            raise RagError(
                ErrorCode.BUILD_GATE_FAILED,
                f"graph-only staging failed: {type(exc).__name__}: {exc}",
            ) from exc
        finally:
            await connection.close()

    async def discard_graph_version(self, graph_version: str) -> None:
        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            for table in (
                "assertion_bindings",
                "assertion_entities",
                "assertions",
                "passage_entities",
                "entities",
            ):
                await connection.execute(
                    f"DELETE FROM {table} WHERE graph_version = ?",
                    (graph_version,),
                )
            await connection.commit()
        except aiosqlite.Error:
            await connection.rollback()
            raise
        finally:
            await connection.close()

    async def activate_graph(self, graph_version: str) -> None:
        await self.set_meta({"graph_version": graph_version})

    async def discard_staged_build(self, corpus_version: str, graph_version: str) -> None:
        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                "DELETE FROM fts_passages WHERE corpus_version = ?",
                (corpus_version,),
            )
            await connection.execute(
                "DELETE FROM passage_versions WHERE corpus_version = ?",
                (corpus_version,),
            )
            await connection.execute(
                "DELETE FROM assertion_bindings WHERE graph_version = ?",
                (graph_version,),
            )
            await connection.execute(
                "DELETE FROM assertion_entities WHERE graph_version = ?",
                (graph_version,),
            )
            await connection.execute(
                "DELETE FROM assertions WHERE graph_version = ?",
                (graph_version,),
            )
            await connection.execute(
                "DELETE FROM passage_entities WHERE graph_version = ?",
                (graph_version,),
            )
            await connection.execute(
                "DELETE FROM entities WHERE graph_version = ?",
                (graph_version,),
            )
            await connection.commit()
        except aiosqlite.Error:
            await connection.rollback()
        finally:
            await connection.close()

    async def activate_build(
        self,
        *,
        corpus_version: str,
        graph_version: str,
        embedding_version: str,
        embedding_dimension: int,
        reranker_version: str,
        schema_version: str,
    ) -> None:
        await self.set_meta(
            {
                "corpus_version": corpus_version,
                "graph_version": graph_version,
                "embedding_version": embedding_version,
                "embedding_dimension": str(embedding_dimension),
                "reranker_version": reranker_version,
                "schema_version": schema_version,
            }
        )

    async def cleanup_inactive_versions(
        self,
        *,
        active_corpus_version: str,
        active_graph_version: str,
    ) -> list[str]:
        """Delete superseded staged rows after an atomic build activation."""

        connection = await self._connect()
        warnings: list[str] = []
        try:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                "DELETE FROM fts_passages WHERE corpus_version <> ?",
                (active_corpus_version,),
            )
            await connection.execute(
                "DELETE FROM passage_versions WHERE corpus_version <> ?",
                (active_corpus_version,),
            )
            for table in (
                "assertion_bindings",
                "assertion_entities",
                "assertions",
                "passage_entities",
                "entities",
            ):
                await connection.execute(
                    f"DELETE FROM {table} WHERE graph_version <> ?",
                    (active_graph_version,),
                )
            await connection.commit()
        except aiosqlite.Error as exc:
            await connection.rollback()
            warnings.append(f"STALE_SQLITE_VERSIONS:{type(exc).__name__}")
        finally:
            await connection.close()
        return warnings

    async def sparse_search(
        self,
        query: str,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[SearchCandidate]:
        corpus_version = await self.get_meta("corpus_version")
        if not corpus_version:
            raise RagError(ErrorCode.INDEX_NOT_READY, "no published corpus version")
        terms = [term for term in re.findall(r"[\w-]+", query, flags=re.UNICODE) if len(term) > 1]
        if not terms:
            return []
        expression = " OR ".join(f'"{term.replace(chr(34), "")}"' for term in terms[:30])
        where = ["fts_passages MATCH ?", "f.corpus_version = ?"]
        params: list[Any] = [expression, corpus_version]
        if filters:
            if filters.document_types:
                placeholders = ",".join("?" for _ in filters.document_types)
                where.append(f"f.document_type IN ({placeholders})")
                params.extend(item.value for item in filters.document_types)
            if filters.languages:
                placeholders = ",".join("?" for _ in filters.languages)
                where.append(f"f.language IN ({placeholders})")
                params.extend(filters.languages)
            if filters.source_ids:
                placeholders = ",".join("?" for _ in filters.source_ids)
                where.append(f"f.source_id IN ({placeholders})")
                params.extend(filters.source_ids)
            if filters.section_titles:
                placeholders = ",".join("?" for _ in filters.section_titles)
                where.append(f"f.section_title IN ({placeholders})")
                params.extend(filters.section_titles)
        params.append(limit)
        sql = f"""
            SELECT p.*, f.corpus_version, bm25(fts_passages) AS rank
            FROM fts_passages f
            JOIN passages p ON p.passage_id = f.passage_id
            WHERE {' AND '.join(where)}
            ORDER BY rank ASC, p.passage_id ASC
            LIMIT ?
        """
        connection = await self._connect()
        try:
            cursor = await connection.execute(sql, params)
            rows = await cursor.fetchall()
        except aiosqlite.Error as exc:
            raise RagError(ErrorCode.FTS_UNAVAILABLE, "FTS5 query failed", retryable=True) from exc
        finally:
            await connection.close()
        candidates: list[SearchCandidate] = []
        for index, row in enumerate(rows, start=1):
            passage = _passage_from_row(row)
            raw_rank = float(row["rank"])
            score = 1.0 / (1.0 + abs(raw_rank))
            matched = sorted(
                {term for term in terms if term.casefold() in passage.text.casefold()},
                key=str.casefold,
            )
            candidates.append(
                SearchCandidate(
                    passage_id=passage.passage_id,
                    source_id=passage.source_id,
                    text=passage.text,
                    section_title=passage.section_title,
                    page_start=passage.page_start,
                    page_end=passage.page_end,
                    retrieval_sources=["fts"],
                    fts_rank=index,
                    fts_score=score,
                    sparse_rank=index,
                    sparse_score=score,
                    matched_terms=matched,
                    metadata=passage.metadata,
                )
            )
        return candidates

    async def fts_search(
        self,
        query: str,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[SearchCandidate]:
        return await self.sparse_search(query, limit, filters)

    async def bge_sparse_candidates(
        self,
        vector: SparseEmbedding,
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[SearchCandidate]:
        search = getattr(self.qdrant, "bge_sparse_search", None)
        if search is None:
            return []
        results = await search(vector, limit, filters)
        passages = await self.get_passages([passage_id for passage_id, _ in results])
        by_id = {passage.passage_id: passage for passage in passages}
        source_map = await self.get_sources(passage.source_id for passage in passages)
        candidates: list[SearchCandidate] = []
        for passage_id, score in results:
            passage = by_id.get(passage_id)
            source = source_map.get(passage.source_id) if passage else None
            if not passage or not source:
                continue
            if filters and not self._matches_filters(source, passage, filters):
                continue
            index = len(candidates) + 1
            candidates.append(
                SearchCandidate(
                    passage_id=passage.passage_id,
                    source_id=passage.source_id,
                    text=passage.text,
                    section_title=passage.section_title,
                    page_start=passage.page_start,
                    page_end=passage.page_end,
                    retrieval_sources=["bge_sparse"],
                    bge_sparse_rank=index,
                    bge_sparse_score=score,
                    metadata=passage.metadata,
                )
            )
        return candidates

    async def dense_candidates(
        self,
        vector: list[float],
        limit: int,
        filters: RetrievalFilters | None = None,
    ) -> list[SearchCandidate]:
        results = await self.qdrant.search(vector, limit, filters)
        passages = await self.get_passages([passage_id for passage_id, _ in results])
        by_id = {passage.passage_id: passage for passage in passages}
        source_map = await self.get_sources(passage.source_id for passage in passages)
        candidates: list[SearchCandidate] = []
        for passage_id, score in results:
            passage = by_id.get(passage_id)
            source = source_map.get(passage.source_id) if passage else None
            if not passage or not source:
                continue
            if filters and not self._matches_filters(source, passage, filters):
                continue
            index = len(candidates) + 1
            candidates.append(
                SearchCandidate(
                    passage_id=passage.passage_id,
                    source_id=passage.source_id,
                    text=passage.text,
                    section_title=passage.section_title,
                    page_start=passage.page_start,
                    page_end=passage.page_end,
                    retrieval_sources=["dense"],
                    dense_rank=index,
                    dense_score=score,
                    metadata=passage.metadata,
                )
            )
        return candidates

    async def get_passages(self, passage_ids: Sequence[str]) -> list[Passage]:
        if not passage_ids:
            return []
        corpus_version = await self.get_meta("corpus_version")
        placeholders = ",".join("?" for _ in passage_ids)
        params: list[Any] = [*passage_ids]
        version_join = ""
        if corpus_version:
            version_join = (
                "JOIN passage_versions pv ON pv.passage_id = p.passage_id "
                "AND pv.corpus_version = ?"
            )
            params = [corpus_version, *passage_ids]
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                f"SELECT p.* FROM passages p {version_join} "
                f"WHERE p.passage_id IN ({placeholders})",
                params,
            )
            rows = await cursor.fetchall()
        finally:
            await connection.close()
        by_id = {row["passage_id"]: _passage_from_row(row) for row in rows}
        return [by_id[passage_id] for passage_id in passage_ids if passage_id in by_id]

    async def get_sources(self, source_ids: Iterable[str]) -> dict[str, SourceDocument]:
        identifiers = sorted(set(source_ids))
        if not identifiers:
            return {}
        placeholders = ",".join("?" for _ in identifiers)
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                f"SELECT * FROM sources WHERE source_id IN ({placeholders})", identifiers
            )
            rows = await cursor.fetchall()
        finally:
            await connection.close()
        return {row["source_id"]: _source_from_row(row) for row in rows}

    async def get_assertions_for_passages(
        self, passage_ids: Sequence[str]
    ) -> list[EvidenceAssertion]:
        if not passage_ids:
            return []
        graph_version = await self.get_meta("graph_version")
        if not graph_version:
            return []
        placeholders = ",".join("?" for _ in passage_ids)
        params = [graph_version, *passage_ids]
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                f"SELECT data_json FROM assertions WHERE graph_version = ? "
                f"AND passage_id IN ({placeholders}) ORDER BY passage_id, assertion_id",
                params,
            )
            rows = await cursor.fetchall()
        finally:
            await connection.close()
        return [EvidenceAssertion.model_validate(json.loads(row["data_json"])) for row in rows]

    async def entity_ids_for_passages(self, passage_ids: Sequence[str]) -> list[str]:
        if not passage_ids:
            return []
        graph_version = await self.get_meta("graph_version")
        if not graph_version:
            return []
        placeholders = ",".join("?" for _ in passage_ids)
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                f"SELECT DISTINCT entity_id FROM passage_entities WHERE graph_version = ? "
                f"AND passage_id IN ({placeholders}) ORDER BY entity_id",
                [graph_version, *passage_ids],
            )
            return [str(row["entity_id"]) for row in await cursor.fetchall()]
        finally:
            await connection.close()

    async def list_graph_entities(self, graph_version: str) -> list[Entity]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "SELECT * FROM entities WHERE graph_version = ? ORDER BY entity_id",
                (graph_version,),
            )
            rows = await cursor.fetchall()
            return [
                Entity(
                    entity_id=row["entity_id"],
                    entity_type=row["entity_type"],
                    canonical_name=row["canonical_name"],
                    aliases=json.loads(row["aliases_json"]),
                    normalization_confidence=float(row["normalization_confidence"]),
                )
                for row in rows
            ]
        finally:
            await connection.close()

    async def list_graph_assertions(self, graph_version: str) -> list[EvidenceAssertion]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                "SELECT data_json FROM assertions WHERE graph_version = ? ORDER BY assertion_id",
                (graph_version,),
            )
            return [
                EvidenceAssertion.model_validate(json.loads(row["data_json"]))
                for row in await cursor.fetchall()
            ]
        finally:
            await connection.close()

    async def list_assertion_bindings(self, graph_version: str) -> list[AssertionBinding]:
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                """
                SELECT assertion_id, entity_id, role, mention_text, mention_start,
                       mention_end, binding_confidence
                FROM assertion_bindings
                WHERE graph_version = ?
                ORDER BY assertion_id, role, entity_id, mention_start
                """,
                (graph_version,),
            )
            return [AssertionBinding.model_validate(dict(row)) for row in await cursor.fetchall()]
        finally:
            await connection.close()

    async def graph_expand(
        self,
        entity_ids: Sequence[str],
        *,
        max_assertions: int,
        max_paths: int,
        max_passages: int,
        filters: RetrievalFilters | None = None,
    ) -> tuple[list[GraphPath], list[SearchCandidate], bool]:
        """Expand only Entity -> EvidenceAssertion -> Passage with hard cardinality limits."""

        graph_version = await self.get_meta("graph_version")
        corpus_version = await self.get_meta("corpus_version")
        if not graph_version or not corpus_version or not entity_ids:
            return [], [], False
        unique_ids = list(dict.fromkeys(entity_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        # One assertion can match once per seed entity. Fetch enough raw rows
        # to apply limits only after semantic path deduplication.
        row_limit = max_assertions * max(1, len(unique_ids)) + 1
        params: list[Any] = [graph_version, *unique_ids, row_limit]
        connection = await self._connect()
        try:
            cursor = await connection.execute(
                f"""
                SELECT ae.entity_id, ae.role, a.assertion_id, a.passage_id, a.data_json
                FROM assertion_entities ae
                JOIN assertions a ON a.assertion_id = ae.assertion_id
                    AND a.graph_version = ae.graph_version
                WHERE ae.graph_version = ? AND ae.entity_id IN ({placeholders})
                ORDER BY ae.entity_id, a.assertion_id, a.passage_id
                LIMIT ?
                """,
                params,
            )
            rows = await cursor.fetchall()
            selected_rows = rows
            related_by_assertion: dict[str, set[str]] = {}
            assertion_ids = list(
                dict.fromkeys(str(row["assertion_id"]) for row in selected_rows)
            )
            if assertion_ids:
                assertion_placeholders = ",".join("?" for _ in assertion_ids)
                related_cursor = await connection.execute(
                    f"""
                    SELECT assertion_id, entity_id
                    FROM assertion_entities
                    WHERE graph_version = ?
                      AND assertion_id IN ({assertion_placeholders})
                    ORDER BY assertion_id, entity_id
                    """,
                    [graph_version, *assertion_ids],
                )
                for related_row in await related_cursor.fetchall():
                    related_by_assertion.setdefault(
                        str(related_row["assertion_id"]), set()
                    ).add(str(related_row["entity_id"]))
        finally:
            await connection.close()
        limit_reached = False
        all_paths: list[GraphPath] = []
        for row in rows:
            assertion = EvidenceAssertion.model_validate(json.loads(row["data_json"]))
            if (
                assertion.validation_status is not ValidationStatus.ACCEPTED
                or assertion.negated
                or assertion.claim_context == "hypothesis"
                or any(
                    warning in {
                        "TEMPORAL_IS_TIME_NOT_BRAIN_REGION",
                        "LOCALIZATION_NOT_LITERAL",
                        "COMPONENT_INTERPRETATION_REJECTED_BY_SOURCE",
                    }
                    for warning in assertion.validation_warnings
                )
            ):
                continue
            try:
                role = AssertionRole(str(row["role"]))
            except ValueError:
                role = AssertionRole.SUPPORTING_ENTITY
            score = assertion.extraction_confidence * 0.5
            all_paths.append(
                GraphPath(
                    entity_id=row["entity_id"],
                    assertion_id=row["assertion_id"],
                    passage_id=row["passage_id"],
                    depth=1,
                    role=role,
                    predicate=assertion.predicate,
                    related_entity_ids=sorted(
                        related_by_assertion.get(str(row["assertion_id"]), set())
                        - {str(row["entity_id"])}
                    ),
                    assertion_confidence=assertion.extraction_confidence,
                    context_match_score=1.0,
                    path_score=score,
                    explanation=(
                        f'Matched entity "{row["entity_id"]}" as {role.value}; '
                        f'assertion predicate is {assertion.predicate}.'
                    ),
                )
            )
        unique_paths = deduplicate_graph_paths(all_paths)
        if len(unique_paths) > max_assertions:
            limit_reached = True
        unique_paths = unique_paths[:max_assertions]
        if len(unique_paths) > max_paths:
            limit_reached = True
        paths = unique_paths[:max_paths]
        all_passage_ids = list(dict.fromkeys(path.passage_id for path in paths))
        if len(all_passage_ids) > max_passages:
            limit_reached = True
        passage_ids = all_passage_ids[:max_passages]
        passages = await self.get_passages(passage_ids)
        source_map = await self.get_sources(passage.source_id for passage in passages)
        filtered: list[Passage] = []
        for passage in passages:
            source = source_map.get(passage.source_id)
            if not source:
                continue
            if filters and not self._matches_filters(source, passage, filters):
                continue
            filtered.append(passage)
        allowed_passage_ids = {passage.passage_id for passage in filtered}
        paths = [path for path in paths if path.passage_id in allowed_passage_ids]
        path_count_by_passage: dict[str, int] = {}
        for path in paths:
            path_count_by_passage[path.passage_id] = (
                path_count_by_passage.get(path.passage_id, 0) + 1
            )
        candidates = [
            SearchCandidate(
                passage_id=passage.passage_id,
                source_id=passage.source_id,
                text=passage.text,
                section_title=passage.section_title,
                page_start=passage.page_start,
                page_end=passage.page_end,
                retrieval_sources=["graph"],
                graph_score=min(1.0, path_count_by_passage.get(passage.passage_id, 1) / 3.0),
                metadata=passage.metadata,
            )
            for passage in filtered
        ]
        return paths, candidates, limit_reached

    @staticmethod
    def _matches_filters(
        source: SourceDocument, passage: Passage, filters: RetrievalFilters
    ) -> bool:
        if filters.document_types and source.document_type not in filters.document_types:
            return False
        if filters.languages and source.language not in filters.languages:
            return False
        if filters.source_ids and source.source_id not in filters.source_ids:
            return False
        if filters.section_titles and (passage.section_title or "") not in filters.section_titles:
            return False
        return True

    async def list_assertion_ids(
        self,
        graph_version: str,
    ) -> set[str]:
        """Return the exact Assertion ID set stored for one graph version."""

        connection = await self._connect()
        try:
            cursor = await connection.execute(
                """
                SELECT assertion_id
                FROM assertions
                WHERE graph_version = ?
                ORDER BY assertion_id
                """,
                (graph_version,),
            )
            return {
                str(row["assertion_id"])
                for row in await cursor.fetchall()
            }
        finally:
            await connection.close()

    async def count_version_rows(
        self,
        corpus_version: str,
        graph_version: str,
    ) -> dict[str, int]:
        connection = await self._connect()
        try:
            queries = {
                "fts_count": (
                    "SELECT COUNT(*) AS count FROM fts_passages WHERE corpus_version = ?",
                    (corpus_version,),
                ),
                "passage_version_count": (
                    "SELECT COUNT(*) AS count FROM passage_versions WHERE corpus_version = ?",
                    (corpus_version,),
                ),
                "assertion_count": (
                    "SELECT COUNT(*) AS count FROM assertions WHERE graph_version = ?",
                    (graph_version,),
                ),
                "entity_count": (
                    "SELECT COUNT(*) AS count FROM entities WHERE graph_version = ?",
                    (graph_version,),
                ),
                "assertion_binding_count": (
                    "SELECT COUNT(*) AS count FROM assertion_bindings WHERE graph_version = ?",
                    (graph_version,),
                ),
                "assertions_without_bindings": (
                    """
                    SELECT COUNT(*) AS count FROM assertions a
                    LEFT JOIN assertion_bindings ab ON ab.assertion_id = a.assertion_id
                        AND ab.graph_version = a.graph_version
                    WHERE a.graph_version = ? AND ab.assertion_id IS NULL
                    """,
                    (graph_version,),
                ),
                "invalid_binding_roles": (
                    """
                    SELECT COUNT(*) AS count FROM assertion_bindings
                    WHERE graph_version = ? AND role NOT IN (
                        'subject','object','paradigm','condition','erp_component_or_band',
                        'measurement','time_window','electrode_or_roi','population',
                        'statistical_method','cognitive_process','tool_function','operation',
                        'parameter','brain_region','procedure','procedure_step',
                        'parameter_setting','signal_feature','supporting_entity'
                    )
                    """,
                    (graph_version,),
                ),
                "orphan_assertions": (
                    """
                    SELECT COUNT(*) AS count FROM assertions a
                    LEFT JOIN passages p ON p.passage_id = a.passage_id
                    LEFT JOIN sources s ON s.source_id = a.source_id
                    WHERE a.graph_version = ?
                      AND (p.passage_id IS NULL OR s.source_id IS NULL)
                    """,
                    (graph_version,),
                ),
                "orphan_assertion_entities": (
                    """
                    SELECT COUNT(*) AS count FROM assertion_entities ae
                    LEFT JOIN assertions a ON a.assertion_id = ae.assertion_id
                        AND a.graph_version = ae.graph_version
                    LEFT JOIN entities e ON e.entity_id = ae.entity_id
                        AND e.graph_version = ae.graph_version
                    WHERE ae.graph_version = ?
                      AND (a.assertion_id IS NULL OR e.entity_id IS NULL)
                    """,
                    (graph_version,),
                ),
                "orphan_passage_entities": (
                    """
                    SELECT COUNT(*) AS count FROM passage_entities pe
                    LEFT JOIN passages p ON p.passage_id = pe.passage_id
                    LEFT JOIN entities e ON e.entity_id = pe.entity_id
                        AND e.graph_version = pe.graph_version
                    WHERE pe.graph_version = ?
                      AND (p.passage_id IS NULL OR e.entity_id IS NULL)
                    """,
                    (graph_version,),
                ),
            }
            counts: dict[str, int] = {}
            for name, (sql, params) in queries.items():
                cursor = await connection.execute(sql, params)
                row = await cursor.fetchone()
                counts[name] = int(row["count"])
            return counts
        finally:
            await connection.close()

    async def status_counts(self) -> dict[str, int]:
        corpus_version = await self.get_meta("corpus_version")
        graph_version = await self.get_meta("graph_version")
        connection = await self._connect()
        try:
            counts: dict[str, int] = {}
            cursor = await connection.execute(
                "SELECT COUNT(*) AS count FROM sources WHERE active = 1"
            )
            counts["source_count"] = int((await cursor.fetchone())["count"])
            if corpus_version:
                cursor = await connection.execute(
                    "SELECT COUNT(*) AS count FROM passage_versions WHERE corpus_version = ?",
                    (corpus_version,),
                )
                counts["passage_count"] = int((await cursor.fetchone())["count"])
            else:
                counts["passage_count"] = 0
            if graph_version:
                cursor = await connection.execute(
                    "SELECT COUNT(*) AS count FROM assertions WHERE graph_version = ?",
                    (graph_version,),
                )
                counts["assertion_count"] = int((await cursor.fetchone())["count"])
                cursor = await connection.execute(
                    "SELECT COUNT(*) AS count FROM entities WHERE graph_version = ?",
                    (graph_version,),
                )
                counts["entity_count"] = int((await cursor.fetchone())["count"])
            else:
                counts["assertion_count"] = 0
                counts["entity_count"] = 0
            return counts
        finally:
            await connection.close()

    async def sqlite_write_preflight(self) -> None:
        """Verify that SQLite accepts a real write transaction and rollback.

        The probe uses a connection-local temporary table and always rolls back, so
        no corpus, graph, FTS, or metadata rows are changed.
        """

        connection = await self._connect()
        try:
            await connection.execute("BEGIN IMMEDIATE")
            await connection.execute(
                """
                CREATE TEMP TABLE IF NOT EXISTS rag_write_preflight(
                    probe_id TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                )
                """
            )
            probe_id = uuid.uuid4().hex
            await connection.execute(
                "INSERT INTO rag_write_preflight(probe_id, value) VALUES(?, ?)",
                (probe_id, 1),
            )
            cursor = await connection.execute(
                "SELECT value FROM rag_write_preflight WHERE probe_id = ?",
                (probe_id,),
            )
            row = await cursor.fetchone()
            if row is None or int(row["value"]) != 1:
                raise RagError(
                    ErrorCode.FTS_UNAVAILABLE,
                    "SQLite write preflight could not read back its probe row",
                )
            await connection.rollback()
        except RagError:
            try:
                await connection.rollback()
            except Exception:
                pass
            raise
        except aiosqlite.Error as exc:
            try:
                await connection.rollback()
            except Exception:
                pass
            raise RagError(
                ErrorCode.FTS_UNAVAILABLE,
                f"SQLite write preflight failed: {exc}",
            ) from exc
        finally:
            await connection.close()

    async def fts_health(self) -> bool:
        try:
            connection = await self._connect()
            try:
                await connection.execute("SELECT COUNT(*) FROM fts_passages")
                return True
            finally:
                await connection.close()
        except (RagError, aiosqlite.Error):
            return False