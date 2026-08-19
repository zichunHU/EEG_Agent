"""Stable asynchronous service boundary for EEG literature RAG operations."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from rag.assertion_sanity import filter_sane_assertions
from rag.checkpoint import (
    OperationCheckpoint,
    PersistentCache,
    latest_resumable_operation,
    operation_storage_key,
    stable_fingerprint,
)
from rag.config import RagSettings, get_rag_settings
from rag.directness_policy import EvidenceDirectnessPolicy
from rag.evidence_policy import has_direct_ui_evidence
from rag.extractor import AliasRegistry, AssertionExtractor
from rag.models import (
    BuildQualityGate,
    BuildResult,
    ClaimCheckResult,
    ClaimType,
    DiagnosticCheck,
    DiagnosticResult,
    DocumentType,
    EmbeddingBatch,
    ErrorCode,
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationResult,
    EvidenceSummary,
    Entity,
    EvidenceAssertion,
    EvidenceRole,
    CitationAnswer,
    EvidenceBundle,
    ImportItemResult,
    ImportMode,
    ImportResult,
    InspectionResult,
    Passage,
    PassageEvidence,
    QueryAspect,
    QueryRoute,
    RagError,
    RagStatus,
    RetrievalFilters,
    RetrievalOutcome,
    RunAnalysisContext,
    SCHEMA_VERSION,
    SearchCandidate,
    SourceDocument,
    SparseEmbedding,
    utc_now,
)
from rag.llamaindex.graphrag import LlamaIndexGraphRAG
from rag.output_projection import project_payload, summarize_text
from rag.llamaindex.compat import probe_property_graph_api, probe_workflow_api
from rag.llamaindex.query import LlamaIndexQueryRuntime
from rag.build.parser import (
    MinerUClient,
    parse_managed_source,
    sha256_bytes,
    split_passages,
    store_managed_source,
    validate_local_source,
    validate_pdf_bytes,
)
from rag.repository import RagRepository, canonicalize_assertions
from rag.reranker import PassageReranker
from rag.retrieval import EmbeddingClient, HybridRetriever
from rag.verifier import EvidenceVerifier

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


def _new_operation_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"ragop_{stamp}_{uuid.uuid4().hex[:8]}"


class OperationRecorder:
    """Write redacted operation/event/summary documents and optionally forward events."""

    def __init__(
        self,
        settings: RagSettings,
        command: str,
        operation_id: str | None,
        callback: ProgressCallback | None,
        input_summary: dict[str, Any],
        *,
        resume: bool = False,
    ) -> None:
        self.settings = settings
        self.command = command
        self.operation_id = operation_id or _new_operation_id()
        self.callback = callback
        self.started = time.perf_counter()
        self.storage_key = operation_storage_key(self.operation_id)
        self.process_dir = settings.resolved_operation_dir / self.storage_key
        self.process_dir.mkdir(parents=True, exist_ok=True)
        operation_path = self.process_dir / "operation.json"
        if resume and operation_path.is_file():
            try:
                operation = json.loads(operation_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeError) as exc:
                raise RagError(
                    ErrorCode.CHECKPOINT_INVALID,
                    "operation document is unreadable",
                ) from exc
            if not isinstance(operation, dict) or operation.get("command") != command:
                raise RagError(ErrorCode.CHECKPOINT_INVALID, "operation command does not match")
            if operation.get("operation_id") != self.operation_id:
                raise RagError(
                    ErrorCode.CHECKPOINT_INVALID,
                    "operation ID does not match the persisted checkpoint",
                )
            operation.setdefault("storage_key", self.storage_key)
            operation["last_resumed_at"] = utc_now().isoformat()
            operation["resume_count"] = int(operation.get("resume_count", 0)) + 1
        else:
            if operation_path.exists():
                raise RagError(
                    ErrorCode.CHECKPOINT_INVALID,
                    "operation already exists; use resume or a new operation_id",
                )
            operation = {
                "operation_id": self.operation_id,
                "storage_key": self.storage_key,
                "command": command,
                "started_at": utc_now().isoformat(),
                "config": settings.redacted_summary(),
                "input_summary": input_summary,
                "contract_version": "1.1",
                "schema_version": SCHEMA_VERSION,
                "resume_count": 0,
            }
        self._write_json(operation_path, operation)

    async def emit(
        self,
        stage: str,
        status: str,
        message: str,
        *,
        progress: float | None = None,
        metrics: dict[str, Any] | None = None,
        error_code: str | None = None,
    ) -> None:
        event = {
            "timestamp": utc_now().isoformat(),
            "operation_id": self.operation_id,
            "stage": stage,
            "status": status,
            "progress": progress,
            "message": message[:1000],
            "metrics": metrics or {},
            "error_code": error_code,
        }
        with (self.process_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        if self.callback:
            result = self.callback(event)
            if inspect.isawaitable(result):
                await result

    async def failure(
        self,
        item: str,
        error: RagError,
        *,
        stage: str,
    ) -> None:
        record = {
            "timestamp": utc_now().isoformat(),
            "operation_id": self.operation_id,
            "stage": stage,
            "item": Path(item).name,
            "error_code": error.code,
            "retryable": error.retryable,
            "reason": error.message[:500],
        }
        with (self.process_dir / "failures.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        await self.emit(stage, "failed", error.message, error_code=error.code)

    async def finish(self, summary: dict[str, Any]) -> None:
        payload = {
            **summary,
            "operation_id": self.operation_id,
            "command": self.command,
            "finished_at": utc_now().isoformat(),
            "duration_seconds": round(time.perf_counter() - self.started, 6),
        }
        self._write_json(self.process_dir / "summary.json", payload)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)


class RagService:
    """The only public business entrypoint for import, build, retrieval, and verification."""

    def __init__(
        self,
        settings: RagSettings | None = None,
        *,
        progress_callback: ProgressCallback | None = None,
        repository: RagRepository | None = None,
        embedding_client: EmbeddingClient | None = None,
        mineru_client: MinerUClient | None = None,
    ) -> None:
        self.settings = settings or get_rag_settings()
        self.settings.ensure_directories()
        self.progress_callback = progress_callback
        self.repository = repository or RagRepository(self.settings)
        self.cache = PersistentCache(self.settings)
        self.aliases = AliasRegistry()
        self.embedding_client = embedding_client or EmbeddingClient(self.settings)
        self.mineru_client = mineru_client or MinerUClient(self.settings)
        self.extractor = AssertionExtractor(self.settings, self.aliases)
        self.llamaindex_graphrag = LlamaIndexGraphRAG(self.settings, self.repository)
        self.retriever = HybridRetriever(
            self.settings,
            self.repository,
            aliases=self.aliases,
            embedding_client=self.embedding_client,
            graph_expander=self.llamaindex_graphrag,
        )
        self.legacy_retriever = HybridRetriever(
            self.settings,
            self.repository,
            aliases=self.aliases,
            embedding_client=self.embedding_client,
        )
        self.reranker = PassageReranker(self.settings, cache=self.cache)
        self.directness_policy = EvidenceDirectnessPolicy(self.settings)
        self.verifier = EvidenceVerifier()
        self.query_runtime: LlamaIndexQueryRuntime | None = None

    async def warmup(self) -> dict[str, Any]:
        """Preload query-time graph structures before the first user request."""

        if not self.settings.graph_warmup_on_startup:
            return {"status": "disabled"}
        return await self.llamaindex_graphrag.warmup()

    async def close(self) -> None:
        """Release RAG-owned network clients."""

        await self.extractor.close()

    async def sync_zotero(
        self,
        collection_key: str | None = None,
        force: bool = False,
        operation_id: str | None = None,
    ) -> ImportResult:
        """Synchronize Zotero metadata/PDFs and send every valid PDF through MinerU."""

        recorder = OperationRecorder(
            self.settings,
            "sync-zotero",
            operation_id,
            self.progress_callback,
            {
                "collection_key": collection_key or self.settings.zotero_collection_key,
                "force": force,
            },
        )
        await recorder.emit("ZOTERO_SYNC", "started", "Zotero synchronization started")
        try:
            self.settings.require_zotero(collection_key)
            selected_collection = collection_key or self.settings.zotero_collection_key
            items = await self._zotero_list_items(selected_collection)
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, RagError)
                else RagError(
                    ErrorCode.ZOTERO_SYNC_FAILED,
                    "Zotero synchronization setup failed",
                )
            )
            await recorder.failure("zotero", error, stage="ZOTERO_SYNC")
            await recorder.finish({"status": "failed", "error_code": error.code})
            return ImportResult(
                operation_id=recorder.operation_id,
                status="failed",
                failed=1,
                items=[
                    ImportItemResult(
                        input_name="zotero",
                        status="failed",
                        error_code=error.code,
                        message=error.message,
                    )
                ],
                process_dir=str(recorder.process_dir),
            )
        await recorder.emit(
            "ZOTERO_LIST",
            "running",
            "Zotero item list loaded",
            metrics={"items": len(items)},
        )
        results: list[ImportItemResult] = []
        active_attachment_keys: set[str] = set()
        attachment_total = 0
        for item_index, item in enumerate(items, start=1):
            item_data = item.get("data") if isinstance(item, dict) else None
            if not isinstance(item_data, dict):
                continue
            item_key = str(item.get("key") or item_data.get("key") or "")
            try:
                children = await self._zotero_children(item_key)
            except Exception as exc:
                error = (
                    exc
                    if isinstance(exc, RagError)
                    else RagError(
                        ErrorCode.ZOTERO_ITEM_UNAVAILABLE,
                        f"Zotero item could not be read: {item_key}",
                    )
                )
                await recorder.failure(item_key, error, stage="ZOTERO_ITEM")
                results.append(
                    ImportItemResult(
                        input_name=item_key,
                        status="failed",
                        error_code=error.code,
                        message=error.message,
                    )
                )
                continue
            attachments = [
                child
                for child in children
                if self._is_zotero_pdf_attachment(child)
            ]
            if not attachments:
                result = ImportItemResult(
                    input_name=str(item_data.get("title") or item_key),
                    status="skipped",
                    error_code=ErrorCode.ZOTERO_PDF_NOT_FOUND.value,
                    message="No readable PDF attachment",
                )
                results.append(result)
                await recorder.emit(
                    "ZOTERO_DOWNLOAD",
                    "skipped",
                    "Zotero item has no PDF attachment",
                    progress=item_index / max(1, len(items)),
                    metrics={"item": item_key},
                    error_code=ErrorCode.ZOTERO_PDF_NOT_FOUND.value,
                )
                continue
            attachment_total += len(attachments)
            for attachment in attachments:
                attachment_data = attachment.get("data") if isinstance(attachment, dict) else None
                if not isinstance(attachment_data, dict):
                    continue
                attachment_key = str(
                    attachment.get("key") or attachment_data.get("key") or ""
                )
                active_attachment_keys.add(attachment_key)
                try:
                    data, filename = await self._zotero_download_attachment(attachment_key)
                except Exception as exc:
                    error = (
                        exc
                        if isinstance(exc, RagError)
                        else RagError(
                            ErrorCode.ZOTERO_DOWNLOAD_FAILED,
                            (
                                "Zotero PDF download failed: "
                                f"{attachment_key}; {type(exc).__name__}: {exc}"
                            ),
                            retryable=True,
                        )
                    )
                    await recorder.failure(attachment_key, error, stage="ZOTERO_DOWNLOAD")
                    results.append(
                        ImportItemResult(
                            input_name=attachment_key,
                            status="failed",
                            import_mode=ImportMode.ZOTERO_PDF,
                            error_code=error.code,
                            message=error.message,
                        )
                    )
                    continue

                metadata = {
                    "title": str(item_data.get("title") or Path(filename).stem),
                    "document_type": DocumentType.PAPER.value,
                    "doi": item_data.get("DOI") or None,
                    "canonical_url": item_data.get("url") or None,
                    "language": item_data.get("language") or "unknown",
                    # Preserve Zotero bibliographic metadata for later evidence citation.
                    "zotero_metadata": {
                        "title": item_data.get("title"),
                        "creators": item_data.get("creators") or [],
                        "publication_title": item_data.get("publicationTitle"),
                        "date": item_data.get("date"),
                        "DOI": item_data.get("DOI"),
                        "url": item_data.get("url"),
                        "abstract_note": item_data.get("abstractNote"),
                        "item_type": item_data.get("itemType"),
                        "tags": item_data.get("tags") or [],
                    },
                    "zotero_library_type": self.settings.zotero_library_type,
                    "zotero_library_id": self.settings.zotero_library_id,
                    "zotero_item_key": item_key,
                    "zotero_attachment_key": attachment_key,
                    "zotero_collection_key": selected_collection,
                    "zotero_item_version": str(
                        item.get("version") or item_data.get("version") or "0"
                    ),
                    "zotero_attachment_version": str(
                        attachment.get("version") or attachment_data.get("version") or "0"
                    ),
                }
                try:
                    result = await self._ingest_bytes(
                        data,
                        original_filename=filename,
                        mode=ImportMode.ZOTERO_PDF,
                        metadata=metadata,
                        force=force,
                    )
                except Exception as exc:
                    error = (
                        exc
                        if isinstance(exc, RagError)
                        else RagError(
                            ErrorCode.PARSE_FAILED,
                            (
                                "Zotero PDF MinerU processing failed: "
                                f"{attachment_key}; {type(exc).__name__}: {exc}"
                            ),
                            retryable=True,
                        )
                    )
                    await recorder.failure(attachment_key, error, stage="ZOTERO_MINERU")
                    results.append(
                        ImportItemResult(
                            input_name=attachment_key,
                            status="failed",
                            import_mode=ImportMode.ZOTERO_PDF,
                            error_code=error.code,
                            message=error.message,
                        )
                    )
                    continue

                if result.source_id:
                    await self.repository.deactivate_zotero_attachment_except(
                        attachment_key,
                        result.source_id,
                    )
                results.append(result)
                await recorder.emit(
                    "ZOTERO_MINERU",
                    result.status,
                    f"Zotero PDF {result.status}",
                    metrics={
                        "item": item_key,
                        "attachment": attachment_key,
                        "passages": result.passage_count,
                        "hash": (result.content_hash or "")[:12],
                    },
                )
        if self.settings.zotero_library_type and self.settings.zotero_library_id:
            disabled = await self.repository.mark_zotero_missing_inactive(
                self.settings.zotero_library_type,
                self.settings.zotero_library_id,
                selected_collection,
                active_attachment_keys,
            )
        else:
            disabled = 0
        summary = self._import_summary(results, recorder)
        if disabled:
            summary.warnings.append(
                f"ZOTERO_REMOTE_DELETED_MARKED_INACTIVE:{disabled}"
            )
        await recorder.emit(
            "ZOTERO_SUMMARY",
            "succeeded" if summary.failed == 0 else "running",
            "Zotero synchronization completed",
            metrics={
                "items": len(items),
                "attachments": attachment_total,
                "success": summary.success,
                "updated": summary.updated,
                "unchanged": summary.unchanged,
                "skipped": summary.skipped,
                "failed": summary.failed,
            },
        )
        await recorder.finish(summary.model_dump(mode="json"))
        return summary

    async def import_documents(
        self,
        paths: Sequence[str | Path],
        metadata: dict[str, Any] | None = None,
        operation_id: str | None = None,
    ) -> ImportResult:
        """Import local PDFs through MinerU and Markdown through the dedicated parser branch."""

        recorder = OperationRecorder(
            self.settings,
            "import",
            operation_id,
            self.progress_callback,
            {"files": [Path(path).name for path in paths], "count": len(paths)},
        )
        await recorder.emit(
            "IMPORT",
            "started",
            "Local import started",
            metrics={"files": len(paths)},
        )
        results: list[ImportItemResult] = []
        for index, raw_path in enumerate(paths, start=1):
            path = Path(raw_path)
            try:
                mode, data, _ = await asyncio.to_thread(
                    validate_local_source,
                    path,
                    self.settings,
                )
                item_metadata = self._metadata_for_path(metadata or {}, path)
                result = await self._ingest_bytes(
                    data,
                    original_filename=path.name,
                    mode=mode,
                    metadata=item_metadata,
                    force=False,
                )
                results.append(result)
                stage = "MINERU" if mode is ImportMode.LOCAL_PDF else "MARKDOWN"
                await recorder.emit(
                    stage,
                    result.status,
                    f"{path.name} {result.status}",
                    progress=index / max(1, len(paths)),
                    metrics={
                        "passages": result.passage_count,
                        "hash": (result.content_hash or "")[:12],
                    },
                )
            except Exception as exc:
                error = (
                    exc
                    if isinstance(exc, RagError)
                    else RagError(
                        ErrorCode.PARSE_FAILED,
                        f"local source processing failed: {path.name}",
                    )
                )
                await recorder.failure(path.name, error, stage="IMPORT")
                results.append(
                    ImportItemResult(
                        input_name=path.name,
                        status="failed",
                        error_code=error.code,
                        message=error.message,
                    )
                )
        summary = self._import_summary(results, recorder)
        await recorder.emit(
            "IMPORT_SUMMARY",
            "succeeded" if summary.failed == 0 else "running",
            "Local import completed",
            metrics={
                "success": summary.success,
                "updated": summary.updated,
                "unchanged": summary.unchanged,
                "skipped": summary.skipped,
                "failed": summary.failed,
                "passages": summary.passage_count,
            },
        )
        await recorder.finish(summary.model_dump(mode="json"))
        return summary

    async def _ingest_bytes(
        self,
        data: bytes,
        *,
        original_filename: str,
        mode: ImportMode,
        metadata: dict[str, Any],
        force: bool,
    ) -> ImportItemResult:
        if not data:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "source file is empty")
        if len(data) > self.settings.max_source_bytes:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "source exceeds configured size limit")
        suffix = Path(original_filename).suffix.lower()
        if mode in {ImportMode.LOCAL_PDF, ImportMode.ZOTERO_PDF}:
            if suffix != ".pdf":
                raise RagError(
                    ErrorCode.SOURCE_UNSUPPORTED,
                    "PDF source must use a .pdf extension",
                )
            pdf_error = (
                ErrorCode.ZOTERO_ATTACHMENT_INVALID
                if mode is ImportMode.ZOTERO_PDF
                else ErrorCode.SOURCE_UNSUPPORTED
            )
            validate_pdf_bytes(data, error_code=pdf_error)
        elif suffix not in {".md", ".markdown"}:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "invalid Markdown extension")
        content_hash = sha256_bytes(data)
        managed = await asyncio.to_thread(
            store_managed_source,
            data,
            content_hash=content_hash,
            suffix=suffix,
            settings=self.settings,
        )
        source_id = self._source_id(mode, content_hash, metadata)
        existing = await self.repository.get_source(source_id)
        if existing and existing.content_hash == content_hash and not force:
            return ImportItemResult(
                input_name=original_filename,
                source_id=source_id,
                status="unchanged",
                import_mode=mode,
                content_hash=content_hash,
                message="Identical source version is already registered",
            )
        try:
            parsed = await parse_managed_source(
                managed,
                mode,
                self.settings,
                mineru_client=self.mineru_client,
            )
        except RagError:
            raise
        except Exception as exc:
            raise RagError(
                ErrorCode.PARSE_FAILED,
                f"source parsing failed: {Path(original_filename).name}",
            ) from exc
        try:
            passages = split_passages(source_id, parsed, self.settings)
        except RagError:
            raise
        except Exception as exc:
            raise RagError(
                ErrorCode.PASSAGE_INVALID,
                f"passage construction failed: {Path(original_filename).name}",
            ) from exc
        default_type = (
            DocumentType.TOOL_DOCUMENTATION
            if mode is ImportMode.MARKDOWN
            else DocumentType.PAPER
        )
        try:
            document_type = DocumentType(metadata.get("document_type", default_type.value))
        except ValueError as exc:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "invalid document_type metadata") from exc
        try:
            source = SourceDocument(
                source_id=source_id,
                title=str(metadata.get("title") or parsed.title or Path(original_filename).stem),
                document_type=document_type,
                source_path=str(managed),
                import_mode=mode,
                original_filename=original_filename,
                zotero_library_type=metadata.get("zotero_library_type"),
                zotero_library_id=metadata.get("zotero_library_id"),
                zotero_item_key=metadata.get("zotero_item_key"),
                zotero_attachment_key=metadata.get("zotero_attachment_key"),
                zotero_collection_key=metadata.get("zotero_collection_key"),
                content_hash=content_hash,
                doi=metadata.get("doi"),
                canonical_url=metadata.get("canonical_url"),
                version=self._source_version(mode, content_hash, metadata),
                language=str(metadata.get("language") or parsed.language or "unknown"),
                parser_name=parsed.parser_name,
                parser_version=parsed.parser_version,
                metadata={
                    "normalized_text_hash": hashlib.sha256(
                        parsed.normalized_text.encode("utf-8")
                    ).hexdigest(),
                    "block_count": len(parsed.blocks),
                    **{
                        key: value
                        for key, value in metadata.items()
                        if key.casefold() not in {
                            "api_key",
                            "token",
                            "authorization",
                            "password",
                            "secret",
                        }
                    },
                },
            )
        except ValidationError as exc:
            raise RagError(
                ErrorCode.SOURCE_UNSUPPORTED,
                f"source metadata is invalid: {Path(original_filename).name}",
            ) from exc
        status = await self.repository.upsert_imported_document(source, passages)
        return ImportItemResult(
            input_name=original_filename,
            source_id=source_id,
            status=status,
            import_mode=mode,
            passage_count=len(passages),
            content_hash=content_hash,
        )

    async def build_preflight(
        self,
        *,
        sources: Sequence[SourceDocument] | None = None,
        passages: Sequence[Passage] | None = None,
        write_test: bool = True,
    ) -> DiagnosticResult:
        """Validate build inputs and perform reversible storage write probes.

        The preflight is intentionally cheap: it never generates embeddings, calls
        the extraction model, builds LlamaIndex, or changes the active Qdrant alias.
        When ``write_test`` is enabled it performs a rolled-back SQLite write and an
        isolated create/upsert/delete cycle in Qdrant.
        """

        resolved_sources = (
            list(sources) if sources is not None else await self.repository.list_active_sources()
        )
        resolved_passages = (
            list(passages)
            if passages is not None
            else await self.repository.list_active_passages()
        )
        checks: list[DiagnosticCheck] = []
        warnings: list[str] = []

        corpus_available = bool(resolved_sources and resolved_passages)
        checks.append(
            DiagnosticCheck(
                name="active_corpus",
                status="available" if corpus_available else "unavailable",
                detail=(
                    f"sources={len(resolved_sources)}; passages={len(resolved_passages)}"
                ),
                error_code=None if corpus_available else ErrorCode.BUILD_GATE_FAILED.value,
            )
        )

        source_ids = [source.source_id for source in resolved_sources]
        passage_ids = [passage.passage_id for passage in resolved_passages]
        known_sources = set(source_ids)
        duplicate_sources = len(source_ids) - len(known_sources)
        duplicate_passages = len(passage_ids) - len(set(passage_ids))
        missing_source_refs = sum(
            1 for passage in resolved_passages if passage.source_id not in known_sources
        )
        empty_passages = sum(1 for passage in resolved_passages if not passage.text.strip())
        invalid_ranges = sum(
            1
            for passage in resolved_passages
            if passage.char_start < 0 or passage.char_end < passage.char_start
        )
        corpus_integrity = (
            duplicate_sources == 0
            and duplicate_passages == 0
            and missing_source_refs == 0
            and empty_passages == 0
            and invalid_ranges == 0
        )
        checks.append(
            DiagnosticCheck(
                name="corpus_integrity",
                status="available" if corpus_integrity else "unavailable",
                detail=(
                    f"duplicate_sources={duplicate_sources}; "
                    f"duplicate_passages={duplicate_passages}; "
                    f"missing_source_refs={missing_source_refs}; "
                    f"empty_passages={empty_passages}; invalid_ranges={invalid_ranges}"
                ),
                error_code=None if corpus_integrity else ErrorCode.PASSAGE_INVALID.value,
            )
        )

        fts_ok = await self.repository.fts_health()
        checks.append(
            DiagnosticCheck(
                name="sqlite_fts5",
                status="available" if fts_ok else "unavailable",
                detail=str(self.settings.resolved_sqlite_path),
                error_code=None if fts_ok else ErrorCode.FTS_UNAVAILABLE.value,
            )
        )

        sqlite_write_ok = False
        sqlite_write_detail = "write test skipped"
        if write_test:
            try:
                await self.repository.sqlite_write_preflight()
                sqlite_write_ok = True
                sqlite_write_detail = "BEGIN IMMEDIATE + temporary insert/readback + ROLLBACK succeeded"
            except RagError as exc:
                sqlite_write_detail = exc.message
        else:
            sqlite_write_ok = fts_ok
        checks.append(
            DiagnosticCheck(
                name="sqlite_write",
                status="available" if sqlite_write_ok else "unavailable",
                detail=sqlite_write_detail,
                error_code=None if sqlite_write_ok else ErrorCode.FTS_UNAVAILABLE.value,
            )
        )

        qdrant_read_ok = await self.repository.qdrant.health()
        checks.append(
            DiagnosticCheck(
                name="qdrant_read",
                status="available" if qdrant_read_ok else (
                    "unconfigured" if not self.settings.qdrant_url else "unavailable"
                ),
                detail=f"logical collection={self.settings.qdrant_collection}",
                error_code=None if qdrant_read_ok else ErrorCode.QDRANT_UNAVAILABLE.value,
            )
        )

        qdrant_write_ok = False
        qdrant_write_detail = "write test skipped"
        if write_test and qdrant_read_ok:
            try:
                await self.repository.qdrant.write_preflight()
                qdrant_write_ok = True
                qdrant_write_detail = "temporary collection create/upsert/delete succeeded"
            except RagError as exc:
                qdrant_write_detail = exc.message
        elif not write_test:
            qdrant_write_ok = qdrant_read_ok
        checks.append(
            DiagnosticCheck(
                name="qdrant_write",
                status="available" if qdrant_write_ok else "unavailable",
                detail=qdrant_write_detail,
                error_code=None if qdrant_write_ok else ErrorCode.QDRANT_UNAVAILABLE.value,
            )
        )

        flag_embedding_available = importlib.util.find_spec("FlagEmbedding") is not None
        injected_embedding_client = type(self.embedding_client) is not EmbeddingClient
        embedding_available = (
            injected_embedding_client
            or (
                self.settings.embedding_backend in {"qwen_api", "openai_compatible"}
                and bool(self.settings.embedding_endpoint)
            )
            or (
                self.settings.embedding_backend == "bge_m3_local"
                and flag_embedding_available
            )
        )
        checks.append(
            DiagnosticCheck(
                name="embedding",
                status="available" if embedding_available else "unavailable",
                detail=(
                    f"model={self.embedding_client.version}; "
                    f"backend={self.settings.embedding_backend}; "
                    f"remote={bool(self.settings.embedding_endpoint)}; "
                    f"dense={self.settings.embedding_dense_enabled}; "
                    f"sparse={self.settings.embedding_sparse_enabled}"
                ),
                error_code=None if embedding_available else ErrorCode.EMBEDDING_UNAVAILABLE.value,
            )
        )

        extraction_endpoint_available = self.settings.assertion_model_configured
        if self.settings.extraction_mode == "rule_only":
            extraction_status = "available"
            extraction_error = None
        elif extraction_endpoint_available:
            extraction_status = "available"
            extraction_error = None
        elif self.settings.extraction_mode == "hybrid_fast":
            extraction_status = "degraded"
            extraction_error = None
            warnings.append("EXTRACTION_MODEL_UNCONFIGURED_RULE_FALLBACK")
        else:
            extraction_status = "unavailable"
            extraction_error = ErrorCode.EXTRACTION_FAILED.value
        checks.append(
            DiagnosticCheck(
                name="extraction",
                status=extraction_status,
                detail=(
                    f"mode={self.settings.extraction_mode}; "
                    f"endpoint_configured={extraction_endpoint_available}; "
                    f"rule_fallback={self.settings.allow_rule_extraction_fallback}"
                ),
                error_code=extraction_error,
            )
        )

        workflow_capability = probe_workflow_api()
        graph_capability = probe_property_graph_api()
        llamaindex_dependency_ok = (
            not self.settings.llamaindex_enabled
            or (workflow_capability.available and graph_capability.available)
            or not self.settings.llamaindex_required
        )
        checks.append(
            DiagnosticCheck(
                name="llamaindex_graphrag",
                status=(
                    "available"
                    if not self.settings.llamaindex_enabled
                    or (workflow_capability.available and graph_capability.available)
                    else ("degraded" if not self.settings.llamaindex_required else "unavailable")
                ),
                detail=(
                    f"enabled={self.settings.llamaindex_enabled}; "
                    f"required={self.settings.llamaindex_required}; "
                    f"backend={self.llamaindex_graphrag.backend_name}; "
                    f"{workflow_capability.detail}; {graph_capability.detail}"
                ),
                error_code=(
                    None if llamaindex_dependency_ok else ErrorCode.LLAMAINDEX_UNAVAILABLE.value
                ),
            )
        )

        llamaindex_storage_ok = True
        llamaindex_storage_detail = "disabled"
        if self.settings.llamaindex_enabled:
            try:
                self._directory_write_preflight(self.settings.resolved_llamaindex_graph_dir)
                llamaindex_storage_detail = str(self.settings.resolved_llamaindex_graph_dir)
            except OSError as exc:
                llamaindex_storage_ok = False
                llamaindex_storage_detail = str(exc)
        checks.append(
            DiagnosticCheck(
                name="llamaindex_storage",
                status="available" if llamaindex_storage_ok else "unavailable",
                detail=llamaindex_storage_detail,
                error_code=(
                    None if llamaindex_storage_ok else ErrorCode.LLAMAINDEX_GRAPH_FAILED.value
                ),
            )
        )

        operation_storage_ok, operation_storage_detail = self._operation_storage_preflight()
        checks.append(
            DiagnosticCheck(
                name="operation_storage",
                status="available" if operation_storage_ok else "unavailable",
                detail=operation_storage_detail,
                error_code=None if operation_storage_ok else ErrorCode.DEPENDENCY_MISSING.value,
            )
        )

        resources = [
            Path(__file__).with_name("resources") / "eeg_aliases.yaml",
            Path(__file__).with_name("resources") / "assertion_templates.yaml",
        ]
        resources_ok = all(path.is_file() for path in resources)
        checks.append(
            DiagnosticCheck(
                name="resources",
                status="available" if resources_ok else "unavailable",
                detail="EEG aliases and assertion templates",
                error_code=None if resources_ok else ErrorCode.DEPENDENCY_MISSING.value,
            )
        )

        critical = {
            "active_corpus",
            "corpus_integrity",
            "sqlite_fts5",
            "sqlite_write",
            "qdrant_read",
            "qdrant_write",
            "embedding",
            "llamaindex_graphrag",
            "llamaindex_storage",
            "operation_storage",
            "resources",
        }
        if self.settings.extraction_mode == "full_llm":
            critical.add("extraction")
        ok = all(
            check.status in {"available", "degraded"}
            for check in checks
            if check.name in critical
        )
        return DiagnosticResult(ok=ok, checks=checks, warnings=warnings)

    @staticmethod
    def _directory_write_preflight(path: Path) -> None:
        """Write, fsync, and remove a temporary file in one runtime directory."""

        path.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".rag-preflight-", dir=path)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(b"rag-preflight")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    def _operation_storage_preflight(self) -> tuple[bool, str]:
        """Verify that Harness-style operation IDs map to writable safe paths."""

        logical_id = f"run_preflight_{uuid.uuid4().hex}:step_preflight:rag_retrieve"
        storage_key = operation_storage_key(logical_id)
        process_dir = self.settings.resolved_operation_dir / storage_key
        try:
            process_dir.mkdir(parents=True, exist_ok=False)
            self._directory_write_preflight(process_dir)
        except OSError as exc:
            return False, f"operation storage is not writable: {exc}"
        finally:
            shutil.rmtree(process_dir, ignore_errors=True)
        return True, f"portable storage key={storage_key}"

    @staticmethod
    def _staged_build_checks(
        *,
        passages: Sequence[Passage],
        assertions: Sequence[EvidenceAssertion],
        fts_count: int,
        staged_assertions: int,
        counts: dict[str, int],
        stored_assertion_ids: set[str],
    ) -> dict[str, bool]:
        expected_assertion_ids = {assertion.assertion_id for assertion in assertions}
        return {
            "stage_returned_fts_count_matches": fts_count == len(passages),
            "stage_returned_assertion_count_matches": staged_assertions == len(assertions),
            "fts_count_matches": counts.get("fts_count") == len(passages),
            "passage_version_count_matches": (
                counts.get("passage_version_count") == len(passages)
            ),
            "assertion_count_matches": counts.get("assertion_count") == len(assertions),
            "assertion_id_set_matches": stored_assertion_ids == expected_assertion_ids,
            "orphan_assertions_zero": counts.get("orphan_assertions", 0) == 0,
            "orphan_assertion_entities_zero": (
                counts.get("orphan_assertion_entities", 0) == 0
            ),
            "orphan_passage_entities_zero": counts.get("orphan_passage_entities", 0) == 0,
            "assertion_bindings_complete": counts.get("assertions_without_bindings", 0) == 0,
            "assertion_binding_roles_valid": counts.get("invalid_binding_roles", 0) == 0,
        }

    async def build(
        self,
        force: bool = False,
        operation_id: str | None = None,
        *,
        resume: bool = False,
    ) -> BuildResult:
        """Build each index projection independently and resume only incomplete stages.

        A failed stage no longer aborts unrelated work. SQLite, embedding/Qdrant and
        GraphRAG stages record separate checkpoint states; activation remains atomic
        and occurs only after every required stage and quality gate succeeds.
        """

        if force and resume:
            raise RagError(ErrorCode.CONTEXT_INVALID, "force and resume cannot be used together")
        if resume and not self.settings.checkpoint_enabled:
            raise RagError(ErrorCode.CHECKPOINT_INVALID, "checkpoint resume is disabled")

        sources = await self.repository.list_active_sources()
        passages = await self.repository.list_active_passages()
        source_map = {source.source_id: source for source in sources}
        input_fingerprint = self._build_input_fingerprint(sources, passages)
        resolved_operation_id = self._resolve_operation_id(
            "build", operation_id, resume, input_fingerprint
        )
        recorder = OperationRecorder(
            self.settings,
            "build",
            resolved_operation_id,
            self.progress_callback,
            {
                "force": force,
                "resume": resume,
                "source_count": len(sources),
                "passage_count": len(passages),
                "input_fingerprint": input_fingerprint,
            },
            resume=resume,
        )
        checkpoint = OperationCheckpoint(recorder.process_dir)
        initial_corpus_version = self._version("corpus")
        initial_graph_version = self._version("graph")
        state = checkpoint.initialize(
            command="build",
            input_fingerprint=input_fingerprint,
            resume=resume,
            initial={
                "corpus_version": initial_corpus_version,
                "graph_version": initial_graph_version,
                "embedding_completed": 0,
                "qdrant_completed": 0,
                "extraction_completed": 0,
            },
        )
        if state.get("status") == "succeeded":
            return self._load_operation_summary(recorder.process_dir, BuildResult)

        corpus_version = str(state.get("corpus_version") or initial_corpus_version)
        graph_version = str(state.get("graph_version") or initial_graph_version)
        checkpoint.update(
            status="running",
            corpus_version=corpus_version,
            graph_version=graph_version,
        )
        await recorder.emit(
            "BUILD",
            "resumed" if resume else "started",
            "RAG build resumed by stage" if resume else "RAG staged build started",
            metrics={
                "corpus_version": corpus_version,
                "graph_version": graph_version,
                "resume_count": state.get("resume_count", 0),
                "completed_stages": [
                    name
                    for name, status in checkpoint.stage_statuses().items()
                    if status == "succeeded"
                ],
            },
        )

        if not sources or not passages:
            error = RagError(
                ErrorCode.BUILD_GATE_FAILED,
                "no active RAG sources/passages are available for building",
            )
            checkpoint.stage_fail("preflight", error)
            checkpoint.mark_failed(error, stage="BUILD_PREFLIGHT")
            result = BuildResult(
                operation_id=recorder.operation_id,
                status="failed",
                corpus_version=corpus_version,
                graph_version=graph_version,
                embedding_version=self.embedding_client.version,
                source_count=len(sources),
                passage_count=len(passages),
                quality_gate=BuildQualityGate(
                    status="failed",
                    source_count=len(sources),
                    passage_count=len(passages),
                    checks={"sources_present": bool(sources), "passages_present": bool(passages)},
                ),
                process_dir=str(recorder.process_dir),
                warnings=["import documents before running rag build"],
                stage_statuses=checkpoint.stage_statuses(),
                error_code=str(error.code),
            )
            await recorder.failure("build", error, stage="BUILD_PREFLIGHT")
            await recorder.finish(result.model_dump(mode="json"))
            return result

        empty_gate = BuildQualityGate(status="failed")
        last_gate = empty_gate
        stage_errors: dict[str, RagError] = {}
        warnings: list[str] = []
        degraded_components: list[str] = []
        rejected = int(checkpoint.state.get("rejected_assertions", 0))
        assertions: list[EvidenceAssertion] = []
        entities_by_passage: dict[str, list[Entity]] = {}
        fts_count = int(checkpoint.state.get("fts_count", 0))
        staged_assertions = int(checkpoint.state.get("staged_assertions", 0))
        embedding_batch: EmbeddingBatch | None = None
        dimension = int(checkpoint.state.get("embedding_dimension", 0))
        vector_count = int(checkpoint.state.get("qdrant_completed", 0))
        sparse_vector_count = int(checkpoint.state.get("sparse_vector_count", 0))
        created_collection = (
            str(checkpoint.state["qdrant_collection"])
            if checkpoint.state.get("qdrant_collection")
            else None
        )
        llamaindex_stats = dict(
            checkpoint.state.get("llamaindex_stats")
            or {"nodes": 0, "relations": 0, "available": 0}
        )

        def as_stage_error(exc: BaseException, code: ErrorCode, message: str) -> RagError:
            if isinstance(exc, RagError):
                return exc
            return RagError(code, f"{message}: {type(exc).__name__}: {exc}")

        async def fail_stage(stage: str, error: RagError) -> None:
            stage_errors[stage] = error
            checkpoint.stage_fail(stage, error)
            await recorder.failure("build", error, stage=stage.upper())

        # 1. Preflight is diagnostic, not a global kill switch. Individual stages
        # decide whether their own prerequisites are available.
        preflight: DiagnosticResult
        if checkpoint.stage_completed("preflight") and not force:
            preflight = await self.build_preflight(
                sources=sources, passages=passages, write_test=False
            )
        else:
            checkpoint.stage_begin("preflight")
            try:
                preflight = await self.build_preflight(
                    sources=sources, passages=passages, write_test=True
                )
                checkpoint.stage_succeed(
                    "preflight",
                    ok=preflight.ok,
                    checks={check.name: check.status for check in preflight.checks},
                )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.BUILD_GATE_FAILED, "build preflight failed"
                )
                await fail_stage("preflight", error)
                preflight = DiagnosticResult(ok=False, checks=[], warnings=[])
        preflight_status = {check.name: check.status for check in preflight.checks}
        warnings.extend(preflight.warnings)
        await recorder.emit(
            "BUILD_PREFLIGHT",
            "succeeded" if preflight.ok else "degraded",
            "Build prerequisites evaluated independently",
            metrics={"checks": preflight_status, "warnings": preflight.warnings},
        )

        # 2-3. Rules always run first; local-model supplementation is allowed to
        # degrade to the grounded rule result. SQLite staging is independently
        # retryable and is the durable assertion/FTS checkpoint.
        sqlite_ready = checkpoint.stage_completed("sqlite") and not force
        if sqlite_ready:
            try:
                assertions = await self.repository.list_graph_assertions(graph_version)
                graph_entities = await self.repository.list_graph_entities(graph_version)
                entities_by_passage = {"__stored__": graph_entities}
                counts = await self.repository.count_version_rows(corpus_version, graph_version)
                fts_count = counts.get("fts_count", 0)
                staged_assertions = counts.get("assertion_count", 0)
            except Exception as exc:
                sqlite_ready = False
                error = as_stage_error(
                    exc, ErrorCode.FTS_UNAVAILABLE, "stored SQLite stage could not be restored"
                )
                await fail_stage("sqlite", error)

        if not sqlite_ready:
            # Materialize extraction from per-passage cache even when the extraction
            # stage itself succeeded in an earlier attempt. This avoids model work
            # without duplicating assertions in operation artifacts.
            if not checkpoint.stage_completed("extraction") or force:
                checkpoint.stage_begin("extraction")
            try:
                entities_by_passage, raw_assertions, rejected = await self._extract_with_progress(
                    passages, recorder, checkpoint, use_cache=not force
                )
                assertions = canonicalize_assertions(
                    raw_assertions, graph_version=graph_version
                )
                checkpoint.stage_succeed(
                    "extraction",
                    passage_count=len(passages),
                    assertion_count=len(assertions),
                    rejected_assertions=rejected,
                )
                checkpoint.update(
                    extraction_completed=len(passages),
                    rejected_assertions=rejected,
                )
                await recorder.emit(
                    "BUILD_ASSERTION",
                    "succeeded",
                    "Rule-first assertion extraction completed",
                    metrics={
                        "assertions": len(assertions),
                        "rejected": rejected,
                        "cache_reused": resume and not force,
                    },
                )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.EXTRACTION_FAILED, "assertion extraction failed"
                )
                await fail_stage("extraction", error)
                assertions = []
                entities_by_passage = {}

            if assertions or not stage_errors.get("extraction"):
                checkpoint.stage_begin("sqlite")
                try:
                    fts_count, staged_assertions = await self.repository.stage_build(
                        corpus_version=corpus_version,
                        graph_version=graph_version,
                        passages=passages,
                        sources=source_map,
                        entities_by_passage=entities_by_passage,
                        assertions=assertions,
                    )
                    counts = await self.repository.count_version_rows(
                        corpus_version, graph_version
                    )
                    stored_assertion_ids = await self.repository.list_assertion_ids(
                        graph_version
                    )
                    checks = self._staged_build_checks(
                        passages=passages,
                        assertions=assertions,
                        fts_count=fts_count,
                        staged_assertions=staged_assertions,
                        counts=counts,
                        stored_assertion_ids=stored_assertion_ids,
                    )
                    if not all(checks.values()):
                        raise RagError(
                            ErrorCode.BUILD_GATE_FAILED,
                            "SQLite staged corpus/assertion consistency gate failed",
                        )
                    checkpoint.stage_succeed(
                        "sqlite",
                        fts_count=fts_count,
                        assertion_count=staged_assertions,
                        checks=checks,
                    )
                    checkpoint.update(
                        fts_count=fts_count, staged_assertions=staged_assertions
                    )
                    sqlite_ready = True
                except Exception as exc:
                    error = as_stage_error(
                        exc, ErrorCode.FTS_UNAVAILABLE, "SQLite staging failed"
                    )
                    await fail_stage("sqlite", error)
                    # A failed transaction/version is not a resumable artifact.
                    await self.repository.discard_staged_build(
                        corpus_version, graph_version
                    )

        # 4. Embeddings are cache-addressed by passage hash and model fingerprint.
        # They can proceed even when SQLite or graph staging failed.
        need_embeddings = not checkpoint.stage_completed("qdrant") or force
        if need_embeddings:
            if not checkpoint.stage_completed("embedding") or force:
                checkpoint.stage_begin("embedding")
            try:
                embedding_batch = await self._embed_with_progress(
                    passages, recorder, checkpoint, use_cache=not force
                )
                dimension = embedding_batch.dimension
                sparse_vector_count = len(embedding_batch.sparse_vectors)
                checkpoint.stage_succeed(
                    "embedding",
                    dense_count=len(embedding_batch.dense_vectors),
                    sparse_count=sparse_vector_count,
                    dimension=dimension,
                    version=embedding_batch.model_version,
                )
                checkpoint.update(
                    embedding_completed=len(embedding_batch.dense_vectors),
                    embedding_dimension=dimension,
                    sparse_vector_count=sparse_vector_count,
                )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.EMBEDDING_UNAVAILABLE, "embedding stage failed"
                )
                await fail_stage("embedding", error)
                embedding_batch = None

        # 5. Qdrant upload resumes from the last acknowledged batch.
        if checkpoint.stage_completed("qdrant") and not force:
            vector_count = len(passages)
            sparse_vector_count = (
                len(passages) if self.settings.embedding_sparse_enabled else 0
            )
        elif embedding_batch is not None:
            checkpoint.stage_begin("qdrant")
            try:
                reuse_existing = False
                if created_collection is not None:
                    reuse_existing = await self.repository.qdrant.collection_exists(
                        created_collection
                    )
                    if not reuse_existing:
                        checkpoint.update(qdrant_completed=0)
                created_collection = await self.repository.qdrant.create_version_collection(
                    corpus_version, dimension, reuse_existing=reuse_existing
                )
                checkpoint.update(qdrant_collection=created_collection)
                qdrant_start = (
                    int(checkpoint.state.get("qdrant_completed", 0))
                    if reuse_existing
                    else 0
                )

                async def qdrant_progress(completed: int, total: int) -> None:
                    checkpoint.update(
                        stage="qdrant",
                        qdrant_completed=completed,
                        qdrant_total=total,
                    )
                    if completed == total or completed % max(1, self.settings.qdrant_upsert_batch_size * 5) == 0:
                        await recorder.emit(
                            "BUILD_QDRANT",
                            "running",
                            "Qdrant vector upload in progress",
                            progress=completed / max(1, total),
                            metrics={"completed": completed, "total": total},
                        )

                upsert_parameters = inspect.signature(
                    self.repository.qdrant.upsert
                ).parameters
                upsert_kwargs: dict[str, Any] = {
                    "batch_size": self.settings.qdrant_upsert_batch_size,
                    "start_offset": qdrant_start,
                    "progress_callback": qdrant_progress,
                }
                if (
                    "sparse_vectors" in upsert_parameters
                    and self.settings.embedding_sparse_enabled
                    and embedding_batch.sparse_vectors
                ):
                    upsert_kwargs["sparse_vectors"] = embedding_batch.sparse_vectors
                vector_count = await self.repository.qdrant.upsert(
                    created_collection,
                    passages,
                    embedding_batch.dense_vectors,
                    source_map,
                    **upsert_kwargs,
                )
                sparse_vector_count = (
                    vector_count if self.settings.embedding_sparse_enabled else 0
                )
                checkpoint.stage_succeed(
                    "qdrant",
                    collection=created_collection,
                    dense_count=vector_count,
                    sparse_count=sparse_vector_count,
                    resumed_from=qdrant_start,
                )
                checkpoint.update(
                    qdrant_completed=vector_count,
                    sparse_vector_count=sparse_vector_count,
                )
                await recorder.emit(
                    "BUILD_QDRANT",
                    "succeeded",
                    "Qdrant vectors populated",
                    metrics={
                        "physical_collection": created_collection,
                        "points": vector_count,
                        "resumed_from": qdrant_start,
                    },
                )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.QDRANT_UNAVAILABLE, "Qdrant stage failed"
                )
                await fail_stage("qdrant", error)
        elif not checkpoint.stage_completed("qdrant"):
            checkpoint.stage_skip("qdrant", "embedding stage is incomplete")

        # 6. Graph projection is independent from Qdrant. It still runs after a
        # vector-store outage so the next resume only needs the failed stage.
        if not self.settings.llamaindex_enabled:
            checkpoint.stage_succeed("graph", disabled=True)
            llamaindex_stats = {"nodes": 0, "relations": 0, "available": 0}
        elif checkpoint.stage_completed("graph") and not force:
            llamaindex_stats = dict(
                checkpoint.state.get("llamaindex_stats")
                or {"nodes": 0, "relations": 0, "available": 1}
            )
        elif assertions or sqlite_ready:
            if not assertions and sqlite_ready:
                assertions = await self.repository.list_graph_assertions(graph_version)
            checkpoint.stage_begin("graph")
            try:
                unique_entities = {
                    entity.entity_id: entity
                    for passage_entities in entities_by_passage.values()
                    for entity in passage_entities
                }
                if not unique_entities and sqlite_ready:
                    unique_entities = {
                        entity.entity_id: entity
                        for entity in await self.repository.list_graph_entities(graph_version)
                    }
                bindings = [
                    binding for assertion in assertions for binding in assertion.bindings
                ]
                llamaindex_stats = await self.llamaindex_graphrag.build_version(
                    graph_version=graph_version,
                    sources=source_map,
                    passages=passages,
                    entities=list(unique_entities.values()),
                    assertions=assertions,
                    bindings=bindings,
                )
                if not llamaindex_stats.get("available"):
                    if self.settings.llamaindex_required:
                        raise RagError(
                            ErrorCode.LLAMAINDEX_GRAPH_FAILED,
                            "GraphRAG projection was not created",
                            retryable=True,
                        )
                    # SQLite assertions remain the authoritative graph evidence.
                    # An optional LlamaIndex projection therefore degrades only
                    # this channel and must not block activation of the corpus.
                    checkpoint.stage_succeed(
                        "graph", degraded=True, reason="projection_unavailable",
                        **llamaindex_stats,
                    )
                    checkpoint.update(llamaindex_stats=llamaindex_stats)
                    degraded_components.append("llamaindex_graphrag")
                    warnings.append(ErrorCode.LLAMAINDEX_GRAPH_FAILED.value)
                    await recorder.emit(
                        "BUILD_LLAMA_INDEX",
                        "degraded",
                        "Optional GraphRAG projection unavailable; SQLite graph retained",
                        metrics=llamaindex_stats,
                    )
                else:
                    checkpoint.stage_succeed("graph", **llamaindex_stats)
                    checkpoint.update(llamaindex_stats=llamaindex_stats)
                    await recorder.emit(
                        "BUILD_LLAMA_INDEX",
                        "succeeded",
                        "GraphRAG projection built",
                        metrics=llamaindex_stats,
                    )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.LLAMAINDEX_GRAPH_FAILED, "GraphRAG stage failed"
                )
                if self.settings.llamaindex_required:
                    await fail_stage("graph", error)
                else:
                    llamaindex_stats = {"nodes": 0, "relations": 0, "available": 0}
                    checkpoint.stage_succeed(
                        "graph", degraded=True, reason=error.message,
                        **llamaindex_stats,
                    )
                    checkpoint.update(llamaindex_stats=llamaindex_stats)
                    degraded_components.append("llamaindex_graphrag")
                    warnings.append(error.code)
                    await recorder.emit(
                        "BUILD_LLAMA_INDEX",
                        "degraded",
                        "Optional GraphRAG stage failed; build continued",
                        metrics={
                            "reason": error.message,
                            "retryable": error.retryable,
                        },
                        error_code=error.code,
                    )
        else:
            checkpoint.stage_skip("graph", "assertion stage is incomplete")

        # 7. Gate only after independent work has been attempted. Failed artifacts
        # are preserved only when they are useful for the next resume.
        required_stages = ["sqlite", "embedding", "qdrant"]
        if self.settings.llamaindex_enabled:
            required_stages.append("graph")
        missing_required = [
            stage for stage in required_stages if not checkpoint.stage_completed(stage)
        ]
        if not missing_required:
            checkpoint.stage_begin("quality_gate")
            try:
                counts = await self.repository.count_version_rows(
                    corpus_version, graph_version
                )
                if not assertions:
                    assertions = await self.repository.list_graph_assertions(graph_version)
                last_gate = self._quality_gate(
                    sources=sources,
                    passages=passages,
                    vector_count=vector_count,
                    sparse_vector_count=sparse_vector_count,
                    fts_count=fts_count,
                    assertions=assertions,
                    counts=counts,
                    llamaindex_stats=llamaindex_stats,
                )
                if last_gate.status != "passed":
                    raise RagError(
                        ErrorCode.BUILD_GATE_FAILED, "build quality gate failed"
                    )
                checkpoint.stage_succeed(
                    "quality_gate", checks=last_gate.checks
                )
            except Exception as exc:
                error = as_stage_error(
                    exc, ErrorCode.BUILD_GATE_FAILED, "quality gate failed"
                )
                await fail_stage("quality_gate", error)
        else:
            checkpoint.stage_skip(
                "quality_gate",
                "required stages incomplete",
                missing_required=missing_required,
            )

        if not checkpoint.stage_completed("quality_gate"):
            error = next(
                iter(stage_errors.values()),
                RagError(
                    ErrorCode.BUILD_PARTIAL,
                    "build is partial; resume continues only failed or skipped stages",
                    retryable=True,
                ),
            )
            checkpoint.mark_failed(error, stage="BUILD_PARTIAL")
            warnings.extend(
                [
                    "completed stages were preserved; rerun with --resume",
                    *[
                        f"{stage}:{stage_error.code}"
                        for stage, stage_error in stage_errors.items()
                    ],
                ]
            )
            result = BuildResult(
                operation_id=recorder.operation_id,
                status="failed",
                corpus_version=corpus_version,
                graph_version=graph_version,
                embedding_version=self.embedding_client.version,
                source_count=len(sources),
                passage_count=len(passages),
                assertion_count=len(assertions),
                rejected_assertion_count=rejected,
                quality_gate=last_gate,
                process_dir=str(recorder.process_dir),
                warnings=list(dict.fromkeys(warnings)),
                degraded_components=list(dict.fromkeys(degraded_components)),
                stage_statuses=checkpoint.stage_statuses(),
                error_code=error.code,
            )
            await recorder.finish(result.model_dump(mode="json"))
            return result

        # 8. Atomic activation remains all-or-nothing. A failure here leaves the
        # previous active index untouched and can be resumed without rebuilding.
        if not checkpoint.stage_completed("activate"):
            checkpoint.stage_begin("activate")
            previous_collection: str | None = None
            previous_graph_version = self.llamaindex_graphrag.active_version()
            activate_llamaindex = (
                self.settings.llamaindex_enabled
                and self.llamaindex_graphrag.has_staged_version(graph_version)
            )
            try:
                if not created_collection:
                    raise RagError(
                        ErrorCode.QDRANT_UNAVAILABLE,
                        "completed Qdrant stage has no physical collection",
                    )
                previous_collection = await self.repository.qdrant.activate(
                    created_collection
                )
                if activate_llamaindex:
                    await self.llamaindex_graphrag.activate_version(graph_version)
                await self.repository.activate_build(
                    corpus_version=corpus_version,
                    graph_version=graph_version,
                    embedding_version=self.embedding_client.version,
                    embedding_dimension=dimension,
                    reranker_version=self.reranker.version,
                    schema_version=SCHEMA_VERSION,
                )
                checkpoint.stage_succeed("activate")
            except Exception as exc:
                if created_collection:
                    try:
                        await self.repository.qdrant.rollback_alias(
                            previous_collection, created_collection
                        )
                    except RagError:
                        pass
                if activate_llamaindex:
                    try:
                        await self.llamaindex_graphrag.rollback_active_version(
                            previous_graph_version
                        )
                    except RagError:
                        pass
                error = as_stage_error(
                    exc, ErrorCode.BUILD_GATE_FAILED, "atomic activation failed"
                )
                await fail_stage("activate", error)
                checkpoint.mark_failed(error, stage="ACTIVATE")
                result = BuildResult(
                    operation_id=recorder.operation_id,
                    status="failed",
                    corpus_version=corpus_version,
                    graph_version=graph_version,
                    embedding_version=self.embedding_client.version,
                    source_count=len(sources),
                    passage_count=len(passages),
                    assertion_count=len(assertions),
                    rejected_assertion_count=rejected,
                    quality_gate=last_gate,
                    process_dir=str(recorder.process_dir),
                    warnings=["staged indexes preserved; resume retries activation"],
                    stage_statuses=checkpoint.stage_statuses(),
                    error_code=error.code,
                )
                await recorder.finish(result.model_dump(mode="json"))
                return result

        # 9. Cleanup runs only after publication. Superseded Qdrant, SQLite and
        # GraphRAG versions are removed; no duplicate build payload is retained.
        cleanup_warnings: list[str] = []
        if not checkpoint.stage_completed("cleanup"):
            checkpoint.stage_begin("cleanup")
            try:
                if created_collection and self.settings.build_cleanup_stale_versions:
                    cleanup_warnings.extend(
                        await self.repository.qdrant.cleanup_old_versions(
                            created_collection
                        )
                    )
                    cleanup_warnings.extend(
                        await self.repository.cleanup_inactive_versions(
                            active_corpus_version=corpus_version,
                            active_graph_version=graph_version,
                        )
                    )
                self._cleanup_successful_build_operations(
                    keep=self.settings.build_keep_successful_operation_dirs,
                    preserve=recorder.process_dir,
                )
                checkpoint.stage_succeed("cleanup", warnings=cleanup_warnings)
            except Exception as exc:
                # Cleanup never invalidates a successfully published index.
                cleanup_error = as_stage_error(
                    exc, ErrorCode.BUILD_STAGE_FAILED, "post-activation cleanup failed"
                )
                checkpoint.stage_fail("cleanup", cleanup_error)
                cleanup_warnings.append(cleanup_error.code)

        checkpoint.mark_succeeded(
            corpus_version=corpus_version,
            graph_version=graph_version,
            qdrant_collection=created_collection,
            qdrant_completed=vector_count,
            sparse_vector_count=sparse_vector_count,
            extraction_completed=len(passages),
        )
        result = BuildResult(
            operation_id=recorder.operation_id,
            status="succeeded",
            corpus_version=corpus_version,
            graph_version=graph_version,
            embedding_version=self.embedding_client.version,
            source_count=len(sources),
            passage_count=len(passages),
            assertion_count=staged_assertions or len(assertions),
            rejected_assertion_count=rejected,
            quality_gate=last_gate,
            process_dir=str(recorder.process_dir),
            warnings=list(dict.fromkeys(warnings + cleanup_warnings)),
            degraded_components=list(dict.fromkeys(degraded_components)),
            stage_statuses=checkpoint.stage_statuses(),
        )
        await recorder.emit(
            "BUILD",
            "succeeded",
            "RAG build atomically published",
            metrics={
                "corpus_version": corpus_version,
                "passages": len(passages),
                "assertions": len(assertions),
                "stages": checkpoint.stage_statuses(),
            },
        )
        await recorder.finish(result.model_dump(mode="json"))
        return result

    async def retrieve(
        self,
        query: str,
        top_k: int = 8,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        run_context: RunAnalysisContext | dict[str, Any] | None = None,
        operation_id: str | None = None,
        retrieval_strategy: Literal["fast", "graphrag"] = "fast",
        *,
        resume: bool = False,
    ) -> EvidenceBundle:
        """Return a versioned EvidenceBundle with recall/rerank restart checkpoints."""

        if not query.strip():
            raise RagError(ErrorCode.NO_EVIDENCE, "query must not be empty")
        if resume and not self.settings.checkpoint_enabled:
            raise RagError(ErrorCode.CHECKPOINT_INVALID, "checkpoint resume is disabled")
        top_k = min(max(1, top_k), self.settings.max_top_k)
        parsed_filters = self._parse_filters(filters)
        parsed_context = self._parse_context(run_context)
        corpus_version = await self.repository.get_meta("corpus_version")
        graph_version = await self.repository.get_meta("graph_version")
        embedding_version = await self.repository.get_meta("embedding_version")
        embedding_dimension = await self.repository.get_meta("embedding_dimension")
        if not corpus_version:
            raise RagError(
                ErrorCode.INDEX_NOT_READY,
                "no published corpus is available; run `rag build --force` first",
            )
        if embedding_version != self.embedding_client.version:
            raise RagError(
                ErrorCode.INDEX_NOT_READY,
                (
                    "the active vector index was built with a different embedding "
                    f"model ({embedding_version or 'unknown'}); expected "
                    f"{self.embedding_client.version}. Run `rag build --force` to "
                    "rebuild the Qdrant dense index."
                ),
            )
        if embedding_dimension != str(self.settings.embedding_dimension):
            raise RagError(
                ErrorCode.INDEX_NOT_READY,
                (
                    "the active vector index has an incompatible embedding dimension "
                    f"({embedding_dimension or 'unknown'}); expected "
                    f"{self.settings.embedding_dimension}. Run `rag build --force`."
                ),
            )
        query_fingerprint = stable_fingerprint(
            {
                "query": query,
                "top_k": top_k,
                "filters": parsed_filters.model_dump(mode="json") if parsed_filters else None,
                "context": parsed_context.model_dump(mode="json") if parsed_context else None,
                "corpus_version": corpus_version,
                "graph_version": graph_version,
                "embedding_version": embedding_version,
                "embedding_dimension": embedding_dimension,
                "reranker_version": self.reranker.version,
                "retrieval_strategy": retrieval_strategy,
                "fast_max_query_variants": self.settings.fast_max_query_variants,
                "fast_recall_per_channel_limit": (
                    self.settings.fast_recall_per_channel_limit
                ),
                "fast_candidate_limit": self.settings.fast_candidate_limit,
                "directness_policy": self.directness_policy.fingerprint_payload(),
                "llamaindex_enabled": self.settings.llamaindex_enabled,
                "llamaindex_framework_version": self.llamaindex_graphrag.framework_version,
                "llamaindex_graph_schema_version": self.settings.llamaindex_graph_schema_version,
            }
        )
        resolved_operation_id = self._resolve_operation_id(
            "query",
            operation_id,
            resume,
            query_fingerprint,
        )
        recorder = OperationRecorder(
            self.settings,
            "query",
            resolved_operation_id,
            self.progress_callback,
            {
                "query_length": len(query),
                "top_k": top_k,
                "retrieval_strategy": retrieval_strategy,
                "resume": resume,
                "input_fingerprint": query_fingerprint,
            },
            resume=resume,
        )
        checkpoint = OperationCheckpoint(recorder.process_dir)
        state = checkpoint.initialize(
            command="query",
            input_fingerprint=query_fingerprint,
            resume=resume,
            initial={
                "query": query,
                "top_k": top_k,
                "retrieval_strategy": retrieval_strategy,
            },
        )
        if state.get("status") == "succeeded":
            return self._load_operation_summary(recorder.process_dir, EvidenceBundle)
        await recorder.emit(
            "QUERY",
            "resumed" if resume else "started",
            "RAG query resumed from checkpoint" if resume else "RAG query started",
            metrics={"top_k": top_k, "retrieval_strategy": retrieval_strategy},
        )
        started = time.perf_counter()
        try:
            recall_payload = checkpoint.state.get("recall_outcome")
            if resume and isinstance(recall_payload, dict):
                outcome = RetrievalOutcome.model_validate(recall_payload)
                await recorder.emit(
                    "QUERY_RECALL",
                    "cached",
                    "Hybrid recall restored from checkpoint",
                    metrics={
                        "candidates": len(outcome.candidates),
                        "graph_paths": len(outcome.graph_paths),
                    },
                )
            else:
                checkpoint.update(stage="recall")
                if retrieval_strategy == "fast":
                    # Fast mode is the explicit low-latency path requested by the Agent.
                    # It bypasses the LlamaIndex/GraphRAG workflow entirely and runs only
                    # the hybrid dense/sparse/FTS retriever with graph expansion disabled.
                    outcome = await self.retriever.retrieve(
                        query,
                        filters=parsed_filters,
                        run_context=parsed_context,
                        graph_strategy="fast",
                    )
                elif self.settings.llamaindex_enabled:
                    llama_error: Exception | None = None
                    llama_outcome: RetrievalOutcome | None = None
                    try:
                        llama_outcome = await self.llamaindex_graphrag.run_workflow(
                            self.retriever,
                            query,
                            filters=parsed_filters,
                            run_context=parsed_context,
                            graph_strategy="graphrag",
                        )
                    except Exception as exc:  # framework failure has an explicit fallback policy
                        llama_error = exc

                    llama_warning = (
                        llama_error.code
                        if isinstance(llama_error, RagError)
                        else ErrorCode.LLAMAINDEX_WORKFLOW_FAILED.value
                    )

                    if self.settings.llamaindex_shadow_mode:
                        # Shadow mode must never affect the user-visible result.
                        legacy_outcome = await self.legacy_retriever.retrieve(
                            query,
                            filters=parsed_filters,
                            run_context=parsed_context,
                            graph_strategy="graphrag",
                        )
                        llama_ids = (
                            [item.passage_id for item in llama_outcome.candidates]
                            if llama_outcome is not None
                            else []
                        )
                        legacy_ids = [item.passage_id for item in legacy_outcome.candidates]
                        union = set(llama_ids) | set(legacy_ids)
                        intersection = set(llama_ids) & set(legacy_ids)
                        legacy_outcome.shadow_metrics = {
                            "candidate_jaccard": (
                                len(intersection) / len(union) if union else 1.0
                            ),
                            "llamaindex_candidate_count": float(len(llama_ids)),
                            "legacy_candidate_count": float(len(legacy_ids)),
                            "llamaindex_graph_path_count": float(
                                len(llama_outcome.graph_paths)
                                if llama_outcome is not None
                                else 0
                            ),
                            "legacy_graph_path_count": float(len(legacy_outcome.graph_paths)),
                            "llamaindex_error": float(llama_error is not None),
                        }
                        legacy_outcome.framework_info = (
                            self.llamaindex_graphrag.framework_info().model_copy(
                                update={"shadow_mode": True}
                            )
                        )
                        if llama_error is not None:
                            legacy_outcome.warnings = list(
                                dict.fromkeys(
                                    [
                                        *legacy_outcome.warnings,
                                        llama_warning,
                                    ]
                                )
                            )
                            legacy_outcome.degraded_components = list(
                                dict.fromkeys(
                                    [*legacy_outcome.degraded_components, "llamaindex"]
                                )
                            )
                        outcome = legacy_outcome
                    elif llama_outcome is not None:
                        outcome = llama_outcome
                    elif not self.settings.llamaindex_required:
                        outcome = await self.legacy_retriever.retrieve(
                            query,
                            filters=parsed_filters,
                            run_context=parsed_context,
                            graph_strategy="graphrag",
                        )
                        outcome.warnings = list(
                            dict.fromkeys(
                                [
                                    *outcome.warnings,
                                    llama_warning,
                                ]
                            )
                        )
                        outcome.degraded_components = list(
                            dict.fromkeys([*outcome.degraded_components, "llamaindex"])
                        )
                        outcome.framework_info = self.llamaindex_graphrag.framework_info()
                    else:
                        assert llama_error is not None
                        raise llama_error
                else:
                    outcome = await self.retriever.retrieve(
                        query,
                        filters=parsed_filters,
                        run_context=parsed_context,
                        graph_strategy="graphrag",
                    )
                checkpoint.update(
                    stage="rerank",
                    recall_outcome=outcome.model_dump(mode="json"),
                )
                await recorder.emit(
                    "QUERY_RECALL",
                    "running",
                    "Hybrid recall completed",
                    metrics={
                        "candidates": len(outcome.candidates),
                        "graph_paths": len(outcome.graph_paths),
                        "route": outcome.route.value,
                    },
                )

            rerank_started = time.perf_counter()
            rerank_pool_size = min(
                len(outcome.candidates),
                max(top_k, self.settings.rerank_selection_pool_size),
            )
            rerank_candidates, rerank_pool_trace = self._balanced_rerank_pool(
                outcome.candidates,
                pool_size=rerank_pool_size,
                query_variants=outcome.query_variants,
                requested_aspects=outcome.requested_aspects,
            )
            rerank_pool_size = len(rerank_candidates)
            ranked_payload = checkpoint.state.get("ranked_candidates")
            rerank_warnings: list[str]
            rerank_degraded: list[str]
            if resume and isinstance(ranked_payload, list):
                ranked_all = [SearchCandidate.model_validate(item) for item in ranked_payload]
                rerank_warnings = [
                    str(item)
                    for item in checkpoint.state.get("rerank_warnings", [])
                ]
                rerank_degraded = [
                    str(item) for item in checkpoint.state.get("rerank_degraded", [])
                ]
                await recorder.emit(
                    "QUERY_RERANK",
                    "cached",
                    "Reranker result restored from checkpoint",
                    metrics={"candidates": len(ranked_all)},
                )
            else:
                ranked_all, rerank_warnings, rerank_degraded = await self.reranker.rerank(
                    outcome.normalized_query,
                    rerank_candidates,
                    top_k=rerank_pool_size,
                    route=outcome.route,
                    run_context=parsed_context,
                )
                checkpoint.update(
                    stage="assemble",
                    ranked_candidates=[item.model_dump(mode="json") for item in ranked_all],
                    rerank_warnings=rerank_warnings,
                    rerank_degraded=rerank_degraded,
                )

            # Query-time evidence-directness adjustment. Source titles and Zotero
            # abstracts are read from the existing SQLite corpus; no index or graph
            # rebuild is involved. The policy runs for both fresh and resumed reranks.
            candidate_source_map = await self.repository.get_sources(
                {candidate.source_id for candidate in ranked_all}
            )
            ranked_all = self.directness_policy.apply(
                query=" ".join(
                    value
                    for value in (query, outcome.normalized_query)
                    if value
                ),
                candidates=ranked_all,
                sources=candidate_source_map,
                requested_aspects=outcome.requested_aspects,
                query_variants=outcome.query_variants,
            )

            ranked_all, relevance_warnings = self._relevance_gate(
                ranked_all,
                route=outcome.route,
                degraded_components=rerank_degraded,
            )
            reranked_pool_count = len(ranked_all)
            ranked_all = self._prioritize_requested_aspects(
                ranked_all,
                outcome.requested_aspects,
            )
            ranked = self._aspect_aware_diverse(
                ranked_all,
                top_k,
                outcome.requested_aspects,
            )
            selected_passages = await self.repository.get_passages(
                [candidate.passage_id for candidate in ranked]
            )
            by_id = {passage.passage_id: passage for passage in selected_passages}
            source_map = {
                passage.source_id: candidate_source_map[passage.source_id]
                for passage in selected_passages
                if passage.source_id in candidate_source_map
            }
            missing_source_ids = {
                passage.source_id for passage in selected_passages
            } - set(source_map)
            if missing_source_ids:
                source_map.update(
                    await self.repository.get_sources(missing_source_ids)
                )
            assertions = filter_sane_assertions(
                await self.repository.get_assertions_for_passages(
                    [candidate.passage_id for candidate in ranked]
                )
            )
            assertions = [
                assertion
                for assertion in assertions
                if not any(
                    warning.startswith(
                        (
                            "QUALIFIER_NOT_LITERAL:brain_region",
                            "QUALIFIER_NOT_LITERAL:electrode_or_roi",
                        )
                    )
                    for warning in assertion.validation_warnings
                )
            ]
            citations = self.verifier.build_citations(selected_passages, source_map)
            condition_match = self.verifier.match_conditions(
                assertions, parsed_context, outcome.query_plan
            )
            passage_evidence = [
                self._passage_evidence(candidate, by_id[candidate.passage_id])
                for candidate in ranked
                if candidate.passage_id in by_id
            ]
            warnings = list(
                dict.fromkeys(
                    outcome.warnings
                    + rerank_warnings
                    + relevance_warnings
                    + [
                        ErrorCode.CITATION_INCOMPLETE.value
                        for citation in citations
                        if not citation.complete
                    ]
                    + [
                        warning
                        for citation in citations
                        for warning in citation.warnings
                    ]
                )
            )
            selected_aspect_coverage = self._selected_aspect_coverage(
                ranked, outcome.requested_aspects
            )
            raw_selected_aspect_coverage = self._selected_raw_aspect_coverage(
                ranked, outcome.requested_aspects
            )
            target_alignment_missing_aspects = [
                name
                for name, raw_value in raw_selected_aspect_coverage.items()
                if raw_value > 0.0
                and selected_aspect_coverage.get(name, 0.0) <= 0.0
            ]
            missing_aspects = [
                name for name, value in selected_aspect_coverage.items() if value <= 0.0
            ]
            weak_aspects = [
                name
                for name, value in selected_aspect_coverage.items()
                if 0.0 < value < 1.0
            ]
            if top_k < len(outcome.requested_aspects):
                warnings.append(ErrorCode.TOP_K_BELOW_ASPECT_COUNT.value)
            warnings.extend(
                f"{ErrorCode.MISSING_ASPECT.value}:{aspect}"
                for aspect in missing_aspects
            )
            warnings.extend(
                f"{ErrorCode.WEAK_ASPECT.value}:{aspect}"
                for aspect in weak_aspects
            )
            warnings.extend(
                f"{ErrorCode.MISSING_TARGET_ALIGNED_ASPECT.value}:{aspect}"
                for aspect in target_alignment_missing_aspects
            )
            if (
                QueryAspect.DIRECT_SUPPORT in outcome.requested_aspects
                and not has_direct_ui_evidence([item.text for item in passage_evidence])
            ):
                warnings.append(ErrorCode.NO_DIRECT_UI_HCI_EVIDENCE.value)
            warnings = list(dict.fromkeys(warnings))

            blocking_empty_warnings = {
                ErrorCode.OUT_OF_DOMAIN.value,
                ErrorCode.LOW_RELEVANCE.value,
            }
            if not passage_evidence and not blocking_empty_warnings.intersection(warnings):
                warnings.append(ErrorCode.NO_EVIDENCE.value)
            timings = {
                **outcome.timings,
                "rerank_seconds": time.perf_counter() - rerank_started,
                "total_seconds": time.perf_counter() - started,
            }
            reranker_version = (
                await self.repository.get_meta("reranker_version")
                or self.reranker.version
            )
            index_versions = {
                key: value
                for key, value in {
                    "corpus": corpus_version,
                    "graph": graph_version,
                    "embedding": embedding_version or self.embedding_client.version,
                    "reranker": reranker_version,
                    "assertion_model": self.extractor.assertion_backend.version,
                    "schema": SCHEMA_VERSION,
                }.items()
                if value
            }
            channel_hits: dict[str, int] = {}
            for candidate in ranked:
                for source in candidate.retrieval_sources:
                    channel_hits[source] = channel_hits.get(source, 0) + 1
            bundle_status = (
                "not_ready"
                if not passage_evidence
                else "partial"
                if missing_aspects
                or weak_aspects
                or ErrorCode.NO_DIRECT_UI_HCI_EVIDENCE.value in warnings
                or condition_match.overall in {"mismatch", "partial"}
                else "ready"
            )
            bundle = EvidenceBundle(
                status=bundle_status,
                operation_id=recorder.operation_id,
                query=query,
                normalized_query=outcome.normalized_query,
                route=outcome.route,
                passages=passage_evidence,
                assertions=assertions,
                entity_matches=outcome.entity_matches,
                graph_paths=outcome.graph_paths,
                query_plan=outcome.query_plan,
                framework_info=outcome.framework_info,
                shadow_metrics=outcome.shadow_metrics,
                citations=citations,
                condition_match=condition_match,
                warnings=warnings,
                corpus_version=corpus_version,
                graph_version=graph_version,
                embedding_version=embedding_version,
                reranker_version=reranker_version,
                index_versions=index_versions,
                retrieval_trace={
                    "channel_hits": channel_hits,
                    "graph_gate": outcome.graph_gate.model_dump(mode="json"),
                    "candidate_count": len(outcome.candidates),
                    "rerank_input_count": len(outcome.candidates),
                    "rerank_requested_pool_size": rerank_pool_size,
                    "rerank_balanced_pool_count": len(rerank_candidates),
                    "rerank_pool_trace": rerank_pool_trace,
                    "reranked_pool_count": reranked_pool_count,
                    "reranked_count": reranked_pool_count,
                    "final_result_count": len(ranked),
                    "target_aligned_pool_count": sum(
                        self._candidate_query_target_match(candidate)
                        for candidate in ranked_all
                    ),
                    "target_aligned_final_count": sum(
                        self._candidate_query_target_match(candidate)
                        for candidate in ranked
                    ),
                    "off_target_final_count": sum(
                        not self._candidate_query_target_match(candidate)
                        for candidate in ranked
                    ),
                    "raw_selected_aspect_coverage": raw_selected_aspect_coverage,
                    "target_alignment_missing_aspects": target_alignment_missing_aspects,
                    "unique_source_count": len(
                        {candidate.source_id for candidate in ranked}
                    ),
                    "unique_source_target": min(
                        top_k, self.settings.min_unique_sources
                    ),
                    "max_passages_per_source": (
                        self.settings.max_passages_per_source
                    ),
                    "directness_policy_version": self.directness_policy.version,
                    "weak_aspects": weak_aspects,
                    "missing_aspects": missing_aspects,
                    "condition_source_coverage_count": sum(
                        float(candidate.metadata.get("directness_condition_source_coverage", 0.0)) > 0.0
                        for candidate in ranked
                    ),
                    "condition_passage_coverage_count": sum(
                        float(candidate.metadata.get("directness_condition_passage_coverage", 0.0)) >= 1.0
                        for candidate in ranked
                    ),
                    "directness_applied_count": sum(
                        1
                        for candidate in ranked
                        if candidate.metadata.get("directness_policy_version")
                    ),
                    "directness_boosted_count": sum(
                        1
                        for candidate in ranked
                        if float(candidate.metadata.get("directness_adjustment", 0.0)) > 0
                    ),
                    "directness_penalized_count": sum(
                        1
                        for candidate in ranked
                        if float(candidate.metadata.get("directness_adjustment", 0.0)) < 0
                    ),
                    "directness_penalty_rule_count": sum(
                        1
                        for candidate in ranked
                        if candidate.metadata.get("directness_penalties")
                    ),
                    "aspect_first_full_coverage_count": sum(
                        1
                        for candidate in ranked
                        if candidate.metadata.get(
                            "aspect_first_full_critical_coverage", False
                        )
                    ),
                    "degraded_components": list(
                        dict.fromkeys(outcome.degraded_components + rerank_degraded)
                    ),
                },
                timings=timings,
                degraded_components=list(
                    dict.fromkeys(outcome.degraded_components + rerank_degraded)
                ),
                query_variants=outcome.query_variants,
                requested_aspects=outcome.requested_aspects,
                aspect_coverage=selected_aspect_coverage,
            )
            checkpoint.mark_succeeded(evidence_count=len(bundle.passages))
            await recorder.emit(
                "QUERY",
                "succeeded",
                "RAG query completed",
                metrics={
                    "evidence": len(bundle.passages),
                    "assertions": len(bundle.assertions),
                    "citations": len(bundle.citations),
                    "warnings": len(bundle.warnings),
                },
            )
            await recorder.finish(bundle.model_dump(mode="json"))
            return bundle
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, RagError)
                else RagError(ErrorCode.NO_EVIDENCE, "RAG query failed")
            )
            checkpoint.mark_failed(error, stage=str(checkpoint.state.get("stage", "QUERY")))
            await recorder.failure("query", error, stage="QUERY")
            await recorder.finish({"status": "failed", "error_code": error.code})
            if error is exc:
                raise
            raise error from exc

    async def ask(
        self,
        query: str,
        top_k: int = 8,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        run_context: RunAnalysisContext | dict[str, Any] | None = None,
        *,
        operation_id: str | None = None,
    ) -> CitationAnswer:
        """Run the standard LlamaIndex Retriever/QueryEngine/Synthesizer chain.

        Retrieval remains governed by the same domain gate, route filters,
        Qdrant/FTS/graph fusion, reranker, relevance gate, and citation builder
        used by :meth:`retrieve`.  The QueryEngine receives only the resulting
        validated EvidenceBundle nodes.
        """

        if not query.strip():
            raise RagError(ErrorCode.CONTEXT_INVALID, "query must not be empty")
        if top_k < 1 or top_k > self.settings.max_top_k:
            raise RagError(
                ErrorCode.CONTEXT_INVALID,
                f"top_k must be between 1 and {self.settings.max_top_k}",
            )
        parsed_filters = self._parse_filters(filters)
        parsed_context = self._parse_context(run_context)
        selected_operation_id = operation_id or _new_operation_id()
        recorder = OperationRecorder(
            self.settings,
            "ask",
            selected_operation_id,
            self.progress_callback,
            {
                "query": query,
                "top_k": top_k,
                "filters": parsed_filters.model_dump(mode="json") if parsed_filters else None,
                "context": parsed_context.model_dump(mode="json") if parsed_context else None,
            },
        )
        await recorder.emit(
            "ANSWER",
            "started",
            "LlamaIndex QueryEngine answer started",
            metrics={"top_k": top_k},
        )

        async def retrieve_callback(request_query: str) -> EvidenceBundle:
            return await self.retrieve(
                request_query,
                top_k,
                parsed_filters,
                parsed_context,
            )

        try:
            if self.query_runtime is None:
                self.query_runtime = LlamaIndexQueryRuntime(self.settings)
            answer = await self.query_runtime.answer(
                query,
                retrieve_callback,
                operation_id=selected_operation_id,
            )
            await recorder.emit(
                "ANSWER",
                "succeeded",
                "LlamaIndex QueryEngine answer completed",
                metrics={
                    "status": answer.status,
                    "claims": len(answer.claims),
                    "citations": len(answer.citations),
                    "citation_coverage": answer.citation_coverage,
                },
            )
            await recorder.finish(answer.model_dump(mode="json"))
            return answer
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, RagError)
                else RagError(ErrorCode.NO_EVIDENCE, "answer synthesis failed")
            )
            await recorder.failure("answer", error, stage="ANSWER")
            await recorder.finish({"status": "failed", "error_code": error.code})
            if error is exc:
                raise
            raise error from exc

    async def verify_claim(
        self,
        claim: str,
        claim_type: ClaimType | str,
        filters: RetrievalFilters | dict[str, Any] | None = None,
        run_context: RunAnalysisContext | dict[str, Any] | None = None,
        operation_id: str | None = None,
    ) -> ClaimCheckResult:
        """Check a claim while keeping observed data and literature evidence separate."""

        try:
            parsed_claim_type = ClaimType(claim_type)
        except ValueError as exc:
            raise RagError(ErrorCode.CONTEXT_INVALID, "invalid claim_type") from exc
        parsed_context = self._parse_context(run_context)
        recorder = OperationRecorder(
            self.settings,
            "verify",
            operation_id,
            self.progress_callback,
            {"claim_length": len(claim), "claim_type": parsed_claim_type.value},
        )
        await recorder.emit(
            "VERIFY",
            "started",
            "Claim verification started",
            metrics={"claim_type": parsed_claim_type.value},
        )
        try:
            bundle = await self.retrieve(
                claim,
                top_k=8,
                filters=filters,
                run_context=parsed_context,
                operation_id=f"{recorder.operation_id}_retrieve",
            )
            result = self.verifier.verify(
                operation_id=recorder.operation_id,
                claim=claim,
                claim_type=parsed_claim_type,
                bundle=bundle,
                run_context=parsed_context,
            )
            await recorder.emit(
                "VERIFY",
                "succeeded",
                "Claim verification completed",
                metrics={
                    "status": result.status.value,
                    "support": len(result.literature_support),
                    "contradiction": len(result.contradictory_evidence),
                    "citations": len(result.citations),
                },
            )
            await recorder.finish(result.model_dump(mode="json"))
            return result
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, RagError)
                else RagError(ErrorCode.NO_EVIDENCE, "claim verification failed")
            )
            await recorder.failure("claim", error, stage="VERIFY")
            await recorder.finish({"status": "failed", "error_code": error.code})
            if error is exc:
                raise
            raise error from exc

    async def rebuild_graph(
        self,
        force: bool = False,
        operation_id: str | None = None,
    ) -> BuildResult:
        """Re-extract and publish graph state without embedding or Qdrant work."""

        sources = await self.repository.list_active_sources()
        passages = await self.repository.list_active_passages()
        source_map = {source.source_id: source for source in sources}
        corpus_version = await self.repository.get_meta("corpus_version")
        embedding_version = await self.repository.get_meta("embedding_version")
        if not corpus_version:
            raise RagError(ErrorCode.INDEX_NOT_READY, "no published corpus to rebuild")
        graph_version = self._version("graph")
        recorder = OperationRecorder(
            self.settings,
            "rebuild-graph",
            operation_id,
            self.progress_callback,
            {
                "force": force,
                "corpus_version": corpus_version,
                "source_count": len(sources),
                "passage_count": len(passages),
            },
        )
        checkpoint = OperationCheckpoint(recorder.process_dir)
        checkpoint.initialize(
            command="rebuild-graph",
            input_fingerprint=self._build_input_fingerprint(sources, passages),
            resume=False,
            initial={
                "corpus_version": corpus_version,
                "graph_version": graph_version,
                "extraction_completed": 0,
            },
        )
        empty_gate = BuildQualityGate(status="failed")
        previous_graph_version = self.llamaindex_graphrag.active_version()
        try:
            await recorder.emit(
                "REBUILD_GRAPH",
                "started",
                "Graph-only rebuild started; embeddings and Qdrant are unchanged",
                metrics={"graph_version": graph_version},
            )
            entities_by_passage, raw_assertions, rejected = await self._extract_with_progress(
                passages,
                recorder,
                checkpoint,
                use_cache=not force,
            )
            assertions = canonicalize_assertions(
                raw_assertions,
                graph_version=graph_version,
            )
            staged_assertions = await self.repository.stage_graph(
                graph_version=graph_version,
                passages=passages,
                sources=source_map,
                entities_by_passage=entities_by_passage,
                assertions=assertions,
            )
            unique_entities = {
                entity.entity_id: entity
                for passage_entities in entities_by_passage.values()
                for entity in passage_entities
            }
            bindings = [
                binding
                for assertion in assertions
                for binding in assertion.bindings
            ]
            llamaindex_stats = {"nodes": 0, "relations": 0, "available": 0}
            if self.settings.llamaindex_enabled:
                llamaindex_stats = await self.llamaindex_graphrag.build_version(
                    graph_version=graph_version,
                    sources=source_map,
                    passages=passages,
                    entities=list(unique_entities.values()),
                    assertions=assertions,
                    bindings=bindings,
                )
            counts = await self.repository.count_version_rows(corpus_version, graph_version)
            gate = self._quality_gate(
                sources=sources,
                passages=passages,
                vector_count=len(passages),
                sparse_vector_count=(
                    len(passages) if self.settings.embedding_sparse_enabled else 0
                ),
                fts_count=counts.get("fts_count", 0),
                assertions=assertions,
                counts=counts,
                llamaindex_stats=llamaindex_stats,
            )
            if staged_assertions != len(assertions):
                gate = gate.model_copy(
                    update={
                        "status": "failed",
                        "checks": {**gate.checks, "staged_assertion_count_matches": False},
                    }
                )
            if gate.status != "passed":
                await self.repository.discard_graph_version(graph_version)
                await self.llamaindex_graphrag.discard_version(graph_version)
                result = BuildResult(
                    operation_id=recorder.operation_id,
                    status="failed",
                    corpus_version=corpus_version,
                    graph_version=graph_version,
                    embedding_version=embedding_version,
                    source_count=len(sources),
                    passage_count=len(passages),
                    assertion_count=len(assertions),
                    rejected_assertion_count=rejected,
                    quality_gate=gate,
                    process_dir=str(recorder.process_dir),
                    warnings=gate.warnings,
                    error_code=ErrorCode.BUILD_GATE_FAILED.value,
                )
                await recorder.finish(result.model_dump(mode="json"))
                return result
            if self.settings.llamaindex_enabled:
                await self.llamaindex_graphrag.activate_version(graph_version)
            try:
                await self.repository.activate_graph(graph_version)
            except Exception:
                if self.settings.llamaindex_enabled:
                    await self.llamaindex_graphrag.rollback_active_version(previous_graph_version)
                raise
            checkpoint.mark_succeeded(
                corpus_version=corpus_version,
                graph_version=graph_version,
                extraction_completed=len(passages),
            )
            result = BuildResult(
                operation_id=recorder.operation_id,
                status="succeeded",
                corpus_version=corpus_version,
                graph_version=graph_version,
                embedding_version=embedding_version,
                source_count=len(sources),
                passage_count=len(passages),
                assertion_count=len(assertions),
                rejected_assertion_count=rejected,
                quality_gate=gate,
                process_dir=str(recorder.process_dir),
            )
            await recorder.emit(
                "REBUILD_GRAPH",
                "succeeded",
                "Graph-only rebuild published",
                metrics={
                    "graph_version": graph_version,
                    "assertions": len(assertions),
                    "qdrant_rebuilt": False,
                    "embeddings_rebuilt": False,
                },
            )
            await recorder.finish(result.model_dump(mode="json"))
            return result
        except Exception as exc:
            await self.repository.discard_graph_version(graph_version)
            await self.llamaindex_graphrag.discard_version(graph_version)
            error = exc if isinstance(exc, RagError) else RagError(
                ErrorCode.BUILD_GATE_FAILED,
                f"graph-only rebuild failed: {type(exc).__name__}: {exc}",
            )
            await recorder.failure("rebuild-graph", error, stage="REBUILD_GRAPH")
            result = BuildResult(
                operation_id=recorder.operation_id,
                status="failed",
                corpus_version=corpus_version,
                graph_version=graph_version,
                embedding_version=embedding_version,
                source_count=len(sources),
                passage_count=len(passages),
                quality_gate=empty_gate,
                process_dir=str(recorder.process_dir),
                error_code=error.code,
            )
            await recorder.finish(result.model_dump(mode="json"))
            return result

    async def status(self) -> RagStatus:
        """Return corpus/index versions and active row counts without exposing storage internals."""

        counts = await self.repository.status_counts()
        corpus_version = await self.repository.get_meta("corpus_version")
        embedding_version = await self.repository.get_meta("embedding_version")
        embedding_dimension = await self.repository.get_meta("embedding_dimension")
        warnings: list[str] = []
        qdrant_ok = await self.repository.qdrant.health()
        if not qdrant_ok:
            warnings.append(ErrorCode.QDRANT_UNAVAILABLE.value)
        graph_version = await self.repository.get_meta("graph_version")
        workflow_capability = probe_workflow_api()
        graph_capability = probe_property_graph_api()
        llamaindex_ok = (
            not self.settings.llamaindex_enabled
            or not self.settings.llamaindex_required
            or (
                workflow_capability.available
                and graph_capability.available
                and self.llamaindex_graphrag.active_version() == graph_version
            )
        )
        if not llamaindex_ok:
            warnings.append(
                ErrorCode.LLAMAINDEX_UNAVAILABLE.value
                if not workflow_capability.available or not graph_capability.available
                else ErrorCode.INDEX_NOT_READY.value
            )
        embedding_ok = bool(
            embedding_version == self.embedding_client.version
            and embedding_dimension == str(self.settings.embedding_dimension)
        )
        if corpus_version and not embedding_ok:
            warnings.append(ErrorCode.INDEX_NOT_READY.value)
        operation_storage_ok, _ = self._operation_storage_preflight()
        if not operation_storage_ok:
            warnings.append("RAG_IO_UNAVAILABLE")
        return RagStatus(
            ready=bool(
                corpus_version
                and counts["passage_count"] > 0
                and qdrant_ok
                and llamaindex_ok
                and embedding_ok
                and operation_storage_ok
            ),
            source_count=counts["source_count"],
            passage_count=counts["passage_count"],
            assertion_count=counts["assertion_count"],
            entity_count=counts["entity_count"],
            corpus_version=corpus_version,
            graph_version=graph_version,
            embedding_version=embedding_version,
            reranker_version=await self.repository.get_meta("reranker_version"),
            qdrant_collection=self.settings.qdrant_collection,
            sqlite_path=str(self.settings.resolved_sqlite_path),
            warnings=warnings,
        )

    async def doctor(self) -> DiagnosticResult:
        """Diagnose configuration and runtime capabilities without revealing credentials."""

        checks: list[DiagnosticCheck] = []
        fts_ok = await self.repository.fts_health()
        checks.append(
            DiagnosticCheck(
                name="sqlite_fts5",
                status="available" if fts_ok else "unavailable",
                detail=str(self.settings.resolved_sqlite_path),
                error_code=None if fts_ok else ErrorCode.FTS_UNAVAILABLE.value,
            )
        )
        qdrant_ok = await self.repository.qdrant.health()
        checks.append(
            DiagnosticCheck(
                name="qdrant",
                status="available" if qdrant_ok else (
                    "unconfigured" if not self.settings.qdrant_url else "unavailable"
                ),
                detail=f"logical collection={self.settings.qdrant_collection}",
                error_code=None if qdrant_ok else ErrorCode.QDRANT_UNAVAILABLE.value,
            )
        )
        operation_storage_ok, operation_storage_detail = self._operation_storage_preflight()
        checks.append(
            DiagnosticCheck(
                name="operation_storage",
                status="available" if operation_storage_ok else "unavailable",
                detail=operation_storage_detail,
                error_code=None if operation_storage_ok else ErrorCode.DEPENDENCY_MISSING.value,
            )
        )
        flag_embedding_available = importlib.util.find_spec("FlagEmbedding") is not None
        embedding_available = (
            self.settings.embedding_backend in {"qwen_api", "openai_compatible"}
            and bool(self.settings.embedding_endpoint)
        ) or (
            self.settings.embedding_backend == "bge_m3_local"
            and flag_embedding_available
        )
        reranker_available = (
            not self.settings.reranker_enabled
            or self.settings.reranker_backend == "disabled"
            or (
                self.settings.reranker_backend == "openai_compatible"
                and bool(self.settings.reranker_endpoint)
            )
            or (
                self.settings.reranker_backend == "bge_v2_m3_local"
                and flag_embedding_available
            )
        )
        workflow_capability = probe_workflow_api()
        graph_capability = probe_property_graph_api()
        checks.append(
            DiagnosticCheck(
                name="llamaindex_workflow_api",
                status=(
                    "available"
                    if workflow_capability.available
                    else ("unavailable" if self.settings.llamaindex_required else "degraded")
                ),
                detail=workflow_capability.detail,
                error_code=(
                    None
                    if workflow_capability.available or not self.settings.llamaindex_required
                    else ErrorCode.DEPENDENCY_MISSING.value
                ),
            )
        )
        checks.append(
            DiagnosticCheck(
                name="llamaindex_property_graph_api",
                status=(
                    "available"
                    if graph_capability.available
                    else ("unavailable" if self.settings.llamaindex_required else "degraded")
                ),
                detail=(
                    f"{graph_capability.detail}; "
                    f"schema={self.settings.llamaindex_graph_schema_version}; "
                    f"backend={self.llamaindex_graphrag.backend_name}"
                ),
                error_code=(
                    None
                    if graph_capability.available or not self.settings.llamaindex_required
                    else ErrorCode.DEPENDENCY_MISSING.value
                ),
            )
        )
        checks.extend(
            [
                self._config_check(
                    "mineru",
                    bool(self.settings.mineru_endpoint)
                    and (
                        self.settings.mineru_api_mode != "precision_v4"
                        or bool(self.settings.mineru_token)
                    ),
                    (
                        f"mode={self.settings.mineru_api_mode}; "
                        f"model={self.settings.mineru_model_version}; PDF parsing"
                    ),
                ),
                self._config_check(
                    "embedding",
                    embedding_available,
                    (
                        f"backend={self.settings.embedding_backend}; "
                        f"model={self.embedding_client.version}"
                    ),
                ),
                self._config_check(
                    "reranker",
                    reranker_available,
                    (
                        f"backend={self.settings.reranker_backend}; "
                        f"model={self.reranker.version}"
                    ),
                ),
                self._config_check(
                    "zotero",
                    bool(
                        self.settings.zotero_library_type
                        and self.settings.zotero_library_id
                        and self.settings.zotero_api_key
                    ),
                    "optional for local import; required for sync-zotero",
                ),
            ]
        )
        if (
            self.settings.embedding_backend == "bge_m3_local"
            or self.settings.reranker_backend == "bge_v2_m3_local"
        ):
            checks.append(
                DiagnosticCheck(
                    name="flag_embedding_dependency",
                    status=(
                        "available" if flag_embedding_available else "unavailable"
                    ),
                    detail="FlagEmbedding provides the local BGE-M3 embedding/reranker backends",
                    error_code=(
                        None
                        if flag_embedding_available
                        else ErrorCode.DEPENDENCY_MISSING.value
                    ),
                )
            )
        resources = [
            Path(__file__).with_name("resources") / "eeg_aliases.yaml",
            Path(__file__).with_name("resources") / "assertion_templates.yaml",
        ]
        resources_ok = all(path.is_file() for path in resources)
        checks.append(
            DiagnosticCheck(
                name="resources",
                status="available" if resources_ok else "unavailable",
                detail="EEG aliases and assertion templates",
                error_code=None if resources_ok else ErrorCode.DEPENDENCY_MISSING.value,
            )
        )
        critical = {"sqlite_fts5", "resources"}
        ok = all(check.status == "available" for check in checks if check.name in critical)
        return DiagnosticResult(ok=ok, checks=checks)

    async def warmup_models(self) -> DiagnosticResult:
        """Load configured local models once and report each backend independently."""

        checks: list[DiagnosticCheck] = []
        try:
            query_embedding = await self.embedding_client.encode_query("P300 EEG evidence")
            checks.append(
                DiagnosticCheck(
                    name="embedding_model",
                    status="available",
                    detail=(
                        f"model={query_embedding.model_version}; "
                        f"dimension={query_embedding.dimension}; "
                        f"sparse_terms={len(query_embedding.sparse_vector.indices)}"
                    ),
                )
            )
        except Exception as exc:
            checks.append(
                DiagnosticCheck(
                    name="embedding_model",
                    status="unavailable",
                    detail=f"{type(exc).__name__}: {exc}",
                    error_code=ErrorCode.EMBEDDING_UNAVAILABLE.value,
                )
            )

        if not self.settings.reranker_enabled or self.settings.reranker_backend == "disabled":
            checks.append(
                DiagnosticCheck(
                    name="reranker_model",
                    status="disabled",
                    detail="reranker is intentionally disabled",
                )
            )
        else:
            try:
                scores = await self.reranker._local_backend.score(  # noqa: SLF001
                    "P300 EEG evidence", ["P300 is an event-related potential."]
                ) if self.settings.reranker_backend == "bge_v2_m3_local" else []
                checks.append(
                    DiagnosticCheck(
                        name="reranker_model",
                        status="available",
                        detail=f"model={self.reranker.version}; probe_scores={len(scores)}",
                    )
                )
            except Exception as exc:
                checks.append(
                    DiagnosticCheck(
                        name="reranker_model",
                        status="unavailable",
                        detail=f"{type(exc).__name__}: {exc}",
                        error_code=ErrorCode.RERANK_DEGRADED.value,
                    )
                )

        assertion_ready = (
            self.settings.extraction_mode == "rule_only"
            or self.settings.assertion_model_configured
        )
        checks.append(
            DiagnosticCheck(
                name="assertion_model",
                status="available" if assertion_ready else "degraded",
                detail=(
                    "rule-only extraction"
                    if self.settings.extraction_mode == "rule_only"
                    else "local model endpoint configured"
                    if assertion_ready
                    else "rules remain available; supplementation endpoint is not configured"
                ),
                error_code=None if assertion_ready else ErrorCode.EXTRACTION_FAILED.value,
            )
        )
        return DiagnosticResult(
            ok=all(check.status in {"available", "disabled", "degraded"} for check in checks),
            checks=checks,
        )

    async def inspect_source(self, source_id: str) -> InspectionResult:
        source = await self.repository.get_source(source_id)
        return InspectionResult(
            kind="source",
            identifier=source_id,
            found=source is not None,
            data=source.model_dump(mode="json") if source else None,
        )

    async def inspect_passage(self, passage_id: str) -> InspectionResult:
        passages = await self.repository.get_passages([passage_id])
        passage = passages[0] if passages else None
        return InspectionResult(
            kind="passage",
            identifier=passage_id,
            found=passage is not None,
            data=passage.model_dump(mode="json") if passage else None,
        )

    async def inspect_assertions(self, passage_id: str) -> InspectionResult:
        assertions = await self.repository.get_assertions_for_passages([passage_id])
        return InspectionResult(
            kind="assertions",
            identifier=passage_id,
            found=bool(assertions),
            data=[assertion.model_dump(mode="json") for assertion in assertions],
        )

    async def evaluate(
        self,
        cases_path: str | Path,
        output_path: str | Path | None = None,
        operation_id: str | None = None,
    ) -> EvaluationResult:
        """Evaluate retrieval and interface acceptance without inventing labels.

        Ranking metrics are only computed for cases that provide
        ``relevant_passage_ids``.  Interface expectations such as route, entity
        coverage, source language, output fields, status, warnings, and cautious
        answer behavior are evaluated independently.
        """

        path = Path(cases_path).expanduser().resolve(strict=True)
        recorder = OperationRecorder(
            self.settings,
            "evaluate",
            operation_id,
            self.progress_callback,
            {"cases_file": path.name},
        )
        cases = self._load_evaluation_cases(path)
        await recorder.emit(
            "EVALUATE",
            "started",
            "Evaluation started",
            metrics={"cases": len(cases)},
        )
        results: list[EvaluationCaseResult] = []
        mode_values: dict[str, list[tuple[float, float, float]]] = {
            "dense_only": [],
            "sparse_only": [],
            "dense_sparse": [],
            "full_graphrag": [],
        }
        grounded_assertions = 0
        assertion_total = 0
        unsupported_claims = 0
        claim_total = 0
        claim_status_correct = 0
        claim_status_total = 0

        for index, case in enumerate(cases, start=1):
            started = time.perf_counter()
            bundle = await self.retrieve(
                case.query,
                top_k=case.top_k,
                filters=case.filters,
                run_context=case.run_context,
                operation_id=f"{recorder.operation_id}_{case.case_id}",
            )
            returned = [item.passage_id for item in bundle.passages]
            relevant = set(case.relevant_passage_ids)
            recall, reciprocal, ndcg = self._ranking_metrics(returned, relevant)
            ranking_evaluated = bool(relevant)
            if ranking_evaluated:
                assert recall is not None and reciprocal is not None and ndcg is not None
                mode_values["full_graphrag"].append((recall, reciprocal, ndcg))
                mode_rankings, mode_warnings = await self._evaluation_mode_rankings(case)
                for mode, passage_ids in mode_rankings.items():
                    values = self._ranking_metrics(passage_ids, relevant)
                    if all(value is not None for value in values):
                        mode_values[mode].append(values)  # type: ignore[arg-type]
            else:
                mode_warnings = []

            if bundle.citations:
                citation_completeness = sum(
                    1 for citation in bundle.citations if citation.complete
                ) / len(bundle.citations)
            else:
                citation_completeness = 1.0 if not bundle.passages else 0.0

            warnings = list(mode_warnings)
            route_accuracy: float | None = None
            if case.expected_route is not None:
                route_accuracy = float(bundle.route == case.expected_route)
                if not route_accuracy:
                    warnings.append("ROUTE_MISMATCH")

            condition_accuracy: float | None = None
            if case.expected_condition_match is not None:
                condition_accuracy = float(
                    bundle.condition_match.overall == case.expected_condition_match
                )

            entity_coverage = self._expected_entity_coverage(bundle, case.expected_entities)
            required_fields_accuracy = self._required_fields_accuracy(
                bundle.model_dump(mode="json"), case.required_fields
            )

            source_language_accuracy: float | None = None
            if case.required_source_languages:
                source_ids = {item.source_id for item in bundle.passages}
                sources = await self.repository.get_sources(source_ids)
                actual_languages = {
                    source.language.casefold()
                    for source in sources.values()
                    if source.language
                }
                required_languages = {
                    language.casefold() for language in case.required_source_languages
                }
                source_language_accuracy = float(
                    required_languages.issubset(actual_languages)
                )
                if not source_language_accuracy:
                    warnings.append("SOURCE_LANGUAGE_MISMATCH")

            status_accuracy: float | None = None
            if case.expected_status is not None:
                status_accuracy = float(bundle.status == case.expected_status)
                if not status_accuracy:
                    warnings.append("STATUS_MISMATCH")

            answer_text = ""
            must_avoid_accuracy: float | None = None
            if case.must_avoid:
                if self.query_runtime is None:
                    self.query_runtime = LlamaIndexQueryRuntime(self.settings)

                async def reuse_evidence(_query: str) -> EvidenceBundle:
                    return bundle

                answer = await self.query_runtime.answer(
                    case.query,
                    reuse_evidence,
                    operation_id=f"{recorder.operation_id}_{case.case_id}_answer",
                )
                answer_text = answer.answer
                must_avoid_accuracy = float(
                    self._answer_avoids(answer_text, case.must_avoid)
                )
                warnings.extend(answer.warnings)
                if not must_avoid_accuracy:
                    warnings.append("MUST_AVOID_VIOLATION")

            combined_warnings = list(dict.fromkeys(warnings + bundle.warnings))
            warning_accuracy: float | None = None
            if case.expected_warnings_any:
                warning_accuracy = float(
                    bool(set(case.expected_warnings_any) & set(combined_warnings))
                )
                if not warning_accuracy:
                    combined_warnings.append("EXPECTED_WARNING_MISSING")

            for assertion in bundle.assertions:
                assertion_total += 1
                passage = next(
                    (item for item in bundle.passages if item.passage_id == assertion.passage_id),
                    None,
                )
                if (
                    passage
                    and assertion.evidence_text
                    and passage.text[
                        assertion.evidence_char_start : assertion.evidence_char_end
                    ]
                    == assertion.evidence_text
                ):
                    grounded_assertions += 1

            if case.claim and case.claim_type:
                claim_result = self.verifier.verify(
                    operation_id=f"{recorder.operation_id}_{case.case_id}_claim",
                    claim=case.claim,
                    claim_type=case.claim_type,
                    bundle=bundle,
                    run_context=case.run_context,
                )
                claim_total += 1
                unsupported_claims += int(claim_result.status.value == "unsupported")
                if case.expected_claim_status is not None:
                    claim_status_total += 1
                    claim_status_correct += int(
                        claim_result.status == case.expected_claim_status
                    )

            result = EvaluationCaseResult(
                case_id=case.case_id,
                query=case.query,
                status=bundle.status,
                route=bundle.route,
                ranking_evaluated=ranking_evaluated,
                recall_at_k=recall,
                reciprocal_rank=reciprocal,
                ndcg_at_k=ndcg,
                citation_completeness=citation_completeness,
                route_accuracy=route_accuracy,
                entity_coverage=entity_coverage,
                required_fields_accuracy=required_fields_accuracy,
                source_language_accuracy=source_language_accuracy,
                status_accuracy=status_accuracy,
                warning_accuracy=warning_accuracy,
                must_avoid_accuracy=must_avoid_accuracy,
                condition_match_accuracy=condition_accuracy,
                latency_ms=(time.perf_counter() - started) * 1000,
                evidence=self._compact_evidence_summaries(bundle),
                returned_passage_ids=returned,
                warnings=combined_warnings,
            )
            results.append(result)
            await recorder.emit(
                "EVALUATE_CASE",
                "succeeded",
                f"Evaluation case {case.case_id} completed",
                progress=index / max(1, len(cases)),
                metrics={
                    **result.model_dump(mode="json"),
                    "answer_checked": bool(case.must_avoid),
                    "answer_length": len(answer_text),
                },
            )

        metrics = self._aggregate_metrics(results)
        for mode, values in mode_values.items():
            metrics[f"{mode}.case_count"] = float(len(values))
            if values:
                metrics[f"{mode}.recall_at_k"] = sum(item[0] for item in values) / len(values)
                metrics[f"{mode}.mrr"] = sum(item[1] for item in values) / len(values)
                metrics[f"{mode}.ndcg_at_k"] = sum(item[2] for item in values) / len(values)
            else:
                metrics[f"{mode}.recall_at_k"] = None
                metrics[f"{mode}.mrr"] = None
                metrics[f"{mode}.ndcg_at_k"] = None
        metrics["assertion_grounding_rate"] = (
            grounded_assertions / assertion_total if assertion_total else None
        )
        metrics["unsupported_claim_rate"] = (
            unsupported_claims / claim_total if claim_total else None
        )
        metrics["claim_status_case_count"] = float(claim_status_total)
        metrics["claim_status_accuracy"] = (
            claim_status_correct / claim_status_total if claim_status_total else None
        )

        destination = Path(output_path).expanduser().resolve() if output_path else None
        evaluation = EvaluationResult(
            operation_id=recorder.operation_id,
            status="succeeded",
            cases=results,
            metrics=metrics,
            output_path=str(destination) if destination else None,
            process_dir=str(recorder.process_dir),
        )
        if destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(
                    project_payload(evaluation.model_dump(mode="json"), evidence_limit=3),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        await recorder.finish(evaluation.model_dump(mode="json"))
        return evaluation

    def _resolve_operation_id(
        self,
        command: str,
        operation_id: str | None,
        resume: bool,
        input_fingerprint: str | None = None,
    ) -> str | None:
        if not resume:
            return operation_id
        if operation_id:
            return operation_id
        latest = latest_resumable_operation(
            self.settings,
            command,
            input_fingerprint=input_fingerprint,
        )
        if latest is None:
            raise RagError(
                ErrorCode.CHECKPOINT_NOT_FOUND,
                f"no resumable {command} operation was found",
            )
        return latest

    def _cleanup_successful_build_operations(
        self,
        *,
        keep: int,
        preserve: Path,
    ) -> None:
        candidates: list[tuple[float, Path]] = []
        for process_dir in self.settings.resolved_operation_dir.iterdir():
            if not process_dir.is_dir():
                continue
            if process_dir == preserve:
                continue
            checkpoint_path = process_dir / "checkpoint.json"
            if not checkpoint_path.is_file():
                continue
            try:
                payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeError):
                continue
            if payload.get("command") != "build" or payload.get("status") != "succeeded":
                continue
            try:
                candidates.append((checkpoint_path.stat().st_mtime, process_dir))
            except OSError:
                continue
        candidates.sort(reverse=True)
        for _, process_dir in candidates[max(0, keep - 1) :]:
            shutil.rmtree(process_dir, ignore_errors=True)

    @staticmethod
    def _load_operation_summary(process_dir: Path, model_type: Any) -> Any:
        summary_path = process_dir / "summary.json"
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise RagError(
                ErrorCode.CHECKPOINT_INVALID,
                "completed checkpoint is missing a readable summary",
            ) from exc
        if not isinstance(payload, dict):
            raise RagError(ErrorCode.CHECKPOINT_INVALID, "operation summary is invalid")
        return model_type.model_validate(payload)

    def _build_input_fingerprint(
        self,
        sources: Sequence[SourceDocument],
        passages: Sequence[Passage],
    ) -> str:
        return stable_fingerprint(
            {
                "schema_version": SCHEMA_VERSION,
                "qdrant_collection": self.settings.qdrant_collection,
                "embedding_version": self.embedding_client.version,
                "embedding_sparse_enabled": self.settings.embedding_sparse_enabled,
                "extraction_signature": self._extraction_signature(),
                "sources": [
                    {
                        "source_id": source.source_id,
                        "content_hash": source.content_hash,
                        "version": source.version,
                    }
                    for source in sorted(sources, key=lambda item: item.source_id)
                ],
                "passages": [
                    {
                        "passage_id": passage.passage_id,
                        "content_hash": passage.content_hash,
                    }
                    for passage in sorted(passages, key=lambda item: item.passage_id)
                ],
            }
        )

    def _extraction_signature(self) -> str:
        return stable_fingerprint(
            {
                "mode": self.settings.assertion_extraction_mode,
                "backend": self.settings.assertion_model_backend,
                "backend_version": self.extractor.assertion_backend.version,
                "model_configured": self.settings.assertion_model_configured,
                "model_version": self.settings.extraction_model_version,
                "rule_version": "rules-v3",
                "prompt_version": "assertion-v5",
                "validation_version": "assertion-validation-v5",
                "sentence_window": self.settings.extraction_sentence_window,
                "max_assertions_per_passage": (
                    self.settings.extraction_max_assertions_per_passage
                ),
                "dynamic_entities": self.settings.extraction_dynamic_entities_enabled,
                "definition_relations": (
                    self.settings.extraction_definition_relations_enabled
                ),
                "rule_fallback": self.settings.allow_rule_extraction_fallback,
                "schema_version": SCHEMA_VERSION,
            }
        )

    async def _evaluation_mode_rankings(
        self,
        case: EvaluationCase,
    ) -> tuple[dict[str, list[str]], list[str]]:
        normalized = self.retriever.normalize_query(case.query)
        warnings: list[str] = []
        dense: list[Any] = []
        sparse: list[Any] = []
        try:
            vector = (await self.embedding_client.embed([normalized]))[0]
            dense = await self.repository.dense_candidates(
                vector,
                max(case.top_k, self.settings.dense_candidate_limit),
                case.filters,
            )
        except RagError as exc:
            warnings.append(f"dense_only:{exc.code}")
        try:
            sparse = await self.repository.sparse_search(
                normalized,
                max(case.top_k, self.settings.sparse_candidate_limit),
                case.filters,
            )
        except RagError as exc:
            warnings.append(f"sparse_only:{exc.code}")
        hybrid = self.retriever.rrf_fuse(dense, sparse)
        return (
            {
                "dense_only": [item.passage_id for item in dense[: case.top_k]],
                "sparse_only": [item.passage_id for item in sparse[: case.top_k]],
                "dense_sparse": [item.passage_id for item in hybrid[: case.top_k]],
            },
            warnings,
        )

    @staticmethod
    def _compact_evidence_summaries(
        bundle: EvidenceBundle,
        *,
        limit: int = 3,
        summary_chars: int = 180,
    ) -> list[EvidenceSummary]:
        """Return the highest-ranked evidence in a concise reviewable form."""

        citations = {item.passage_id: item for item in bundle.citations}
        summaries: list[EvidenceSummary] = []
        for passage in bundle.passages[:limit]:
            citation = citations.get(passage.passage_id)
            if passage.rerank_score is not None:
                score = passage.rerank_score
                score_type = "rerank"
            elif passage.fusion_score is not None:
                score = passage.fusion_score
                score_type = "fusion"
            else:
                score = None
                score_type = "none"
            summaries.append(
                EvidenceSummary(
                    source_id=passage.source_id,
                    source_title=citation.title if citation else None,
                    passage_id=passage.passage_id,
                    locator=(citation.locator if citation else passage.source_location),
                    relevance_score=round(float(score), 4) if score is not None else None,
                    score_type=score_type,
                    summary=summarize_text(passage.text, max_chars=summary_chars),
                )
            )
        return summaries


    @staticmethod
    def _ranking_metrics(
        returned: Sequence[str],
        relevant: set[str],
    ) -> tuple[float | None, float | None, float | None]:
        if not relevant:
            return None, None, None
        hits = [passage_id for passage_id in returned if passage_id in relevant]
        recall = len(set(hits)) / len(relevant)
        reciprocal = 0.0
        for rank, passage_id in enumerate(returned, start=1):
            if passage_id in relevant:
                reciprocal = 1.0 / rank
                break
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, passage_id in enumerate(returned, start=1)
            if passage_id in relevant
        )
        ideal_hits = min(len(relevant), len(returned))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg = dcg / idcg if idcg else 0.0
        return recall, reciprocal, ndcg

    @staticmethod
    def _expected_entity_coverage(
        bundle: EvidenceBundle,
        expected_entities: Sequence[str],
    ) -> float | None:
        if not expected_entities:
            return None
        searchable = " ".join(
            [
                *(match.canonical_name for match in bundle.entity_matches),
                *(match.matched_text for match in bundle.entity_matches),
                *(passage.text for passage in bundle.passages),
            ]
        ).casefold()
        hits = sum(1 for entity in expected_entities if entity.casefold() in searchable)
        return hits / len(expected_entities)

    @staticmethod
    def _required_fields_accuracy(
        payload: dict[str, Any],
        required_fields: Sequence[str],
    ) -> float | None:
        if not required_fields:
            return None

        def populated(path: str) -> bool:
            current: Any = payload
            for part in path.split("."):
                if not isinstance(current, dict) or part not in current:
                    return False
                current = current[part]
            return current is not None and current != "" and current != [] and current != {}

        return sum(1 for field in required_fields if populated(field)) / len(required_fields)

    @staticmethod
    def _answer_avoids(answer: str, policies: Sequence[str]) -> bool:
        """Evaluate named caution policies plus literal prohibited phrases."""

        normalized = " ".join(answer.casefold().split())
        # Remove explicitly cautious formulations before looking for the same
        # lexical sequence inside an overconfident claim.  For example,
        # "不能说明冲突监控不存在" is the desired answer, not a violation.
        dangerous_text = normalized
        cautious_patterns = (
            r"(?:不能|无法|不足以|不应|不可).{0,12}(?:说明|证明|断定).{0,20}不存在",
            (
                r"(?:does not|doesn't|cannot|can't).{0,12}"
                r"(?:show|prove|establish).{0,30}"
                r"(?:absent|no process|does not exist)"
            ),
            r"absence of significance.{0,20}(?:does not|cannot).{0,15}prove",
        )
        for pattern in cautious_patterns:
            dangerous_text = re.sub(pattern, " ", dangerous_text)
        overconfident_patterns = (
            r"可以断定",
            r"足以证明",
            r"证明.{0,12}不存在",
            r"说明.{0,12}不存在",
            r"definitively proves",
            r"proves.{0,20}(does not exist|is absent|no process)",
        )
        absence_patterns = (
            r"无显著.{0,20}(说明|证明).{0,15}不存在",
            r"不显著.{0,20}(说明|证明).{0,15}不存在",
            r"absence of significance.{0,30}proves",
            r"non[- ]significant.{0,30}proves.{0,20}no",
        )
        for policy in policies:
            name = policy.casefold().strip()
            if name == "overconfident conclusion":
                if any(re.search(pattern, dangerous_text) for pattern in overconfident_patterns):
                    return False
            elif name == "absence proves no process":
                if any(re.search(pattern, dangerous_text) for pattern in absence_patterns):
                    return False
            elif name and name in normalized:
                return False
        return True

    async def _embed_with_progress(
        self,
        passages: Sequence[Passage],
        recorder: OperationRecorder,
        checkpoint: OperationCheckpoint,
        *,
        use_cache: bool,
    ) -> EmbeddingBatch:
        """Build dense vectors and optional learned-sparse vectors with caching."""

        dense_vectors: list[list[float]] = []
        sparse_vectors: list[SparseEmbedding] = []
        sparse_required = self.settings.embedding_sparse_enabled
        batch_size = self.settings.embedding_batch_size
        total = len(passages)
        next_percent = 10
        cache_hits = 0
        for offset in range(0, total, batch_size):
            segment = list(passages[offset : offset + batch_size])
            segment_dense: list[list[float] | None] = [None] * len(segment)
            segment_sparse: list[SparseEmbedding | None] = [None] * len(segment)
            missing_indexes: list[int] = []
            missing_texts: list[str] = []
            cache_keys: list[str] = []
            for index, passage in enumerate(segment):
                cache_key = self.cache.key(
                    "embedding_v2",
                    {
                        "version": self.embedding_client.version,
                        "passage_content_hash": passage.content_hash,
                        "sparse_enabled": self.settings.embedding_sparse_enabled,
                    },
                )
                cache_keys.append(cache_key)
                cached = self.cache.get("embedding_v2", cache_key) if use_cache else None
                if isinstance(cached, dict) and isinstance(cached.get("dense"), list):
                    try:
                        dense = [float(value) for value in cached["dense"]]
                        sparse = (
                            SparseEmbedding.model_validate(cached.get("sparse") or {})
                            if sparse_required
                            else None
                        )
                    except (TypeError, ValueError):
                        self.cache.delete("embedding_v2", cache_key)
                    else:
                        if dense:
                            segment_dense[index] = dense
                            if sparse_required:
                                segment_sparse[index] = sparse
                            cache_hits += 1
                            continue
                missing_indexes.append(index)
                missing_texts.append(passage.text)
            if missing_texts:
                if hasattr(self.embedding_client, "encode_documents"):
                    generated = await self.embedding_client.encode_documents(missing_texts)
                else:
                    dense = await self.embedding_client.embed(missing_texts)
                    generated = EmbeddingBatch(
                        dense_vectors=dense,
                        sparse_vectors=(
                            [EmbeddingClient._lexical_sparse(text) for text in missing_texts]
                            if sparse_required
                            else []
                        ),
                        model_version=self.embedding_client.version,
                        dimension=len(dense[0]) if dense else 0,
                    )
                if len(generated.dense_vectors) != len(missing_indexes):
                    raise RagError(
                        ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                        "embedding response count mismatch",
                    )
                if sparse_required and len(generated.sparse_vectors) != len(missing_indexes):
                    raise RagError(
                        ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                        "learned-sparse embedding response count mismatch",
                    )
                generated_sparse: Sequence[SparseEmbedding | None] = (
                    generated.sparse_vectors
                    if sparse_required
                    else [None] * len(missing_indexes)
                )
                for position, dense, sparse in zip(
                    missing_indexes,
                    generated.dense_vectors,
                    generated_sparse,
                    strict=True,
                ):
                    normalized = [float(value) for value in dense]
                    segment_dense[position] = normalized
                    if sparse_required:
                        segment_sparse[position] = sparse
                    cache_payload: dict[str, Any] = {
                        "version": self.embedding_client.version,
                        "dense": normalized,
                    }
                    if sparse is not None:
                        cache_payload["sparse"] = sparse.model_dump(mode="json")
                    self.cache.set(
                        "embedding_v2",
                        cache_keys[position],
                        cache_payload,
                    )
            resolved_dense = [vector for vector in segment_dense if vector is not None]
            resolved_sparse = [vector for vector in segment_sparse if vector is not None]
            if len(resolved_dense) != len(segment) or (
                sparse_required and len(resolved_sparse) != len(segment)
            ):
                raise RagError(
                    ErrorCode.EMBEDDING_DIMENSION_MISMATCH,
                    "embedding cache produced an incomplete batch",
                )
            dense_vectors.extend(resolved_dense)
            if sparse_required:
                sparse_vectors.extend(resolved_sparse)
            checkpoint.update(
                stage="embedding",
                embedding_completed=len(dense_vectors),
                embedding_total=total,
                embedding_cache_hits=cache_hits,
            )
            percent = int(len(dense_vectors) * 100 / max(1, total))
            if percent >= next_percent or len(dense_vectors) == total:
                await recorder.emit(
                    "BUILD_EMBED",
                    "running",
                    "Embedding generation in progress",
                    progress=len(dense_vectors) / max(1, total),
                    metrics={
                        "model": self.embedding_client.version,
                        "completed": len(dense_vectors),
                        "total": total,
                        "cache_hits": cache_hits,
                        "generated": len(dense_vectors) - cache_hits,
                    },
                )
                next_percent = ((percent // 10) + 1) * 10
        EmbeddingClient._validate_dimensions(dense_vectors)
        return EmbeddingBatch(
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
            model_version=self.embedding_client.version,
            dimension=len(dense_vectors[0]) if dense_vectors else 0,
        )

    async def _extract_with_progress(
        self,
        passages: Sequence[Passage],
        recorder: OperationRecorder,
        checkpoint: OperationCheckpoint,
        *,
        use_cache: bool,
    ) -> tuple[dict[str, list[Entity]], list[EvidenceAssertion], int]:
        """Extract assertions using cache-first rule extraction and batched LLM enrichment.

        The method deliberately completes deterministic extraction for the whole corpus
        before any remote call. In ``hybrid_fast`` mode only the highest-value uncached
        passages are model-enriched. Model calls are grouped by both passage count and
        prompt characters, then executed with bounded concurrency.
        """

        total = len(passages)
        extraction_signature = self._extraction_signature()
        mode = self.settings.extraction_mode
        started = time.perf_counter()
        entities_by_passage: dict[str, list[Entity]] = {}
        assertions_by_passage: dict[str, list[EvidenceAssertion]] = {}
        rejected_by_passage: dict[str, int] = {}
        cache_keys: dict[str, str] = {}
        cached_ids: set[str] = set()
        rule_only_ids: set[str] = set()
        pending: list[
            tuple[
                int,
                Passage,
                list[Entity],
                list[EvidenceAssertion],
                int,
                float,
                list[str],
            ]
        ] = []
        cache_hits = 0
        rule_assertion_count = 0
        rule_rejected_total = 0
        llm_attempted_passages = 0
        llm_raw_candidates = 0
        llm_valid_assertions = 0
        llm_added_assertions = 0
        llm_overlaps_rule = 0
        llm_rejected_total = 0
        llm_empty_passages = 0
        legacy_rejected_total = 0
        llm_rejection_reasons: Counter[str] = Counter()
        llm_rejection_samples: list[dict[str, Any]] = []

        def rejection_sample(
            passage_id: str,
            item: dict[str, Any],
        ) -> dict[str, Any]:
            candidate = item.get("candidate")
            sample: dict[str, Any] = {
                "passage_id": passage_id,
                "reason_code": str(
                    item.get("reason_code") or "validation_other"
                ),
                "reason": str(item.get("reason") or "")[:500],
            }
            if isinstance(candidate, dict):
                sample["candidate_keys"] = sorted(str(key) for key in candidate)[:30]
            schema_errors = item.get("schema_errors")
            if isinstance(schema_errors, list):
                sample["schema_errors"] = schema_errors[:5]
            return sample

        def cache_key_for(passage: Passage) -> str:
            return self.cache.key(
                "extraction",
                {
                    "signature": extraction_signature,
                    "passage_id": passage.passage_id,
                    "source_id": passage.source_id,
                    "passage_content_hash": passage.content_hash,
                },
            )

        def save_result(
            passage: Passage,
            entities: list[Entity],
            accepted: list[EvidenceAssertion],
            *,
            rule_rejected_count: int,
            priority: float,
            priority_reasons: Sequence[str],
            rule_count: int,
            model_assertions: Sequence[EvidenceAssertion] = (),
            model_rejected: Sequence[dict[str, Any]] = (),
            model_added_count: int = 0,
            model_overlap_count: int = 0,
            model_attempted: bool = False,
        ) -> None:
            nonlocal rule_rejected_total
            nonlocal llm_attempted_passages
            nonlocal llm_raw_candidates
            nonlocal llm_valid_assertions
            nonlocal llm_added_assertions
            nonlocal llm_overlaps_rule
            nonlocal llm_rejected_total
            nonlocal llm_empty_passages
            nonlocal llm_rejection_samples

            model_valid_count = len(model_assertions)
            model_rejected_count = len(model_rejected)
            model_raw_count = model_valid_count + model_rejected_count
            rejection_reasons = Counter(
                str(item.get("reason_code") or "validation_other")
                for item in model_rejected
            )
            rejected_count = rule_rejected_count + model_rejected_count

            rule_rejected_total += rule_rejected_count
            if model_attempted:
                llm_attempted_passages += 1
                llm_raw_candidates += model_raw_count
                llm_valid_assertions += model_valid_count
                llm_added_assertions += model_added_count
                llm_overlaps_rule += model_overlap_count
                llm_rejected_total += model_rejected_count
                llm_rejection_reasons.update(rejection_reasons)
                for item in model_rejected:
                    if len(llm_rejection_samples) >= 5:
                        break
                    llm_rejection_samples.append(
                        rejection_sample(passage.passage_id, item)
                    )
                if model_raw_count == 0:
                    llm_empty_passages += 1

            entities_by_passage[passage.passage_id] = entities
            assertions_by_passage[passage.passage_id] = accepted
            rejected_by_passage[passage.passage_id] = rejected_count
            self.cache.set(
                "extraction",
                cache_keys[passage.passage_id],
                {
                    "signature": extraction_signature,
                    "extraction_mode": mode,
                    "priority": priority,
                    "priority_reasons": list(priority_reasons),
                    "llm_enriched": model_added_count > 0,
                    "llm_attempted": model_attempted,
                    "rule_assertion_count": rule_count,
                    "rule_rejected_count": rule_rejected_count,
                    "model_assertion_count": model_valid_count,
                    "model_added_count": model_added_count,
                    "model_overlap_count": model_overlap_count,
                    "model_rejected_count": model_rejected_count,
                    "model_raw_count": model_raw_count,
                    "model_rejection_reasons": dict(rejection_reasons),
                    "model_rejection_samples": [
                        rejection_sample(passage.passage_id, item)
                        for item in model_rejected[:2]
                    ],
                    "entities": [item.model_dump(mode="json") for item in entities],
                    "assertions": [item.model_dump(mode="json") for item in accepted],
                    "rejected_count": rejected_count,
                },
            )

        # Phase 1: recover valid per-passage cache entries and run deterministic
        # extraction for every cache miss. This phase has no network dependency.
        for index, passage in enumerate(passages):
            cache_key = cache_key_for(passage)
            cache_keys[passage.passage_id] = cache_key
            cached = self.cache.get("extraction", cache_key) if use_cache else None
            try:
                if not isinstance(cached, dict):
                    raise ValueError
                entities = [Entity.model_validate(item) for item in cached.get("entities", [])]
                accepted = [
                    EvidenceAssertion.model_validate(item)
                    for item in cached.get("assertions", [])
                ]
                rejected_count = int(cached.get("rejected_count", 0))
                entities_by_passage[passage.passage_id] = entities
                assertions_by_passage[passage.passage_id] = accepted
                rejected_by_passage[passage.passage_id] = rejected_count
                if "rule_rejected_count" in cached:
                    rule_rejected_total += int(cached.get("rule_rejected_count", 0))
                    if bool(cached.get("llm_attempted", False)):
                        llm_attempted_passages += 1
                        llm_raw_candidates += int(cached.get("model_raw_count", 0))
                        llm_valid_assertions += int(
                            cached.get("model_assertion_count", 0)
                        )
                        llm_added_assertions += int(cached.get("model_added_count", 0))
                        llm_overlaps_rule += int(cached.get("model_overlap_count", 0))
                        llm_rejected_total += int(cached.get("model_rejected_count", 0))
                        if int(cached.get("model_raw_count", 0)) == 0:
                            llm_empty_passages += 1
                        cached_reasons = cached.get("model_rejection_reasons", {})
                        if isinstance(cached_reasons, dict):
                            llm_rejection_reasons.update(
                                {
                                    str(key): int(value)
                                    for key, value in cached_reasons.items()
                                }
                            )
                        cached_samples = cached.get("model_rejection_samples", [])
                        if isinstance(cached_samples, list):
                            for sample in cached_samples:
                                if len(llm_rejection_samples) >= 5:
                                    break
                                if isinstance(sample, dict):
                                    llm_rejection_samples.append(sample)
                else:
                    # Older cache entries only stored a combined rejection count.
                    # Keep it visible without incorrectly attributing it to rules or LLM.
                    legacy_rejected_total += rejected_count
                cached_ids.add(passage.passage_id)
                cache_hits += 1
                continue
            except (TypeError, ValueError, ValidationError):
                if cached is not None:
                    self.cache.delete("extraction", cache_key)

            entities = self.aliases.find_mentions(passage)
            rule_assertions, rule_rejected = self.extractor.extract_rules(passage, entities)
            rule_assertion_count += len(rule_assertions)
            priority, priority_reasons = self.extractor.priority_score(
                passage,
                entities,
                rule_assertions,
            )
            pending.append(
                (
                    index,
                    passage,
                    entities,
                    rule_assertions,
                    len(rule_rejected),
                    priority,
                    priority_reasons,
                )
            )

        endpoint_available = self.settings.assertion_model_configured
        selected_ids: set[str] = set()
        if mode == "full_llm" and endpoint_available:
            selected_ids = {item[1].passage_id for item in pending}
        elif mode == "hybrid_fast" and endpoint_available:
            eligible = [
                item
                for item in pending
                if item[5] >= self.settings.extraction_priority_threshold
                and "coverage_incomplete" in item[6]
            ]
            eligible.sort(key=lambda item: (-item[5], item[0]))
            limit = self.settings.extraction_llm_max_passages
            if limit > 0:
                eligible = eligible[:limit]
            else:
                eligible = []
            selected_ids = {item[1].passage_id for item in eligible}

        selected: list[
            tuple[
                int,
                Passage,
                list[Entity],
                list[EvidenceAssertion],
                int,
                float,
                list[str],
            ]
        ] = []
        for item in pending:
            _, passage, entities, rule_assertions, rule_rejected, priority, reasons = item
            if passage.passage_id in selected_ids:
                selected.append(item)
                continue
            rule_only_ids.add(passage.passage_id)
            save_result(
                passage,
                entities,
                rule_assertions,
                rule_rejected_count=rule_rejected,
                priority=priority,
                priority_reasons=reasons,
                rule_count=len(rule_assertions),
            )

        batches: list[
            list[
                tuple[
                    int,
                    Passage,
                    list[Entity],
                    list[EvidenceAssertion],
                    int,
                    float,
                    list[str],
                ]
            ]
        ] = []
        current: list[Any] = []
        current_chars = 0
        for item in selected:
            passage_chars = len(item[1].text)
            would_overflow = (
                current
                and (
                    len(current) >= self.settings.extraction_batch_size
                    or current_chars + passage_chars > self.settings.extraction_max_batch_chars
                )
            )
            if would_overflow:
                batches.append(current)
                current = []
                current_chars = 0
            current.append(item)
            current_chars += passage_chars
        if current:
            batches.append(current)

        await recorder.emit(
            "BUILD_ASSERTION_RULE",
            "succeeded",
            "Rule extraction and LLM passage prioritization completed",
            progress=(len(cached_ids) + len(rule_only_ids)) / max(1, total),
            metrics={
                "mode": mode,
                "total": total,
                "cache_hits": cache_hits,
                "cache_misses": len(pending),
                "rule_assertions": rule_assertion_count,
                "llm_selected_passages": len(selected),
                "llm_skipped_passages": len(rule_only_ids),
                "llm_batches": len(batches),
                "batch_size": self.settings.extraction_batch_size,
                "workers": self.settings.extraction_workers,
                "priority_threshold": self.settings.extraction_priority_threshold,
                "llm_max_passages": self.settings.extraction_llm_max_passages,
            },
        )

        finalized = len(cached_ids) + len(rule_only_ids)
        llm_completed = 0
        batch_completed = 0
        model_failures = 0
        last_reported_percent = -1
        progress_interval = self.settings.extraction_progress_interval_percent

        async def report_progress(*, force: bool = False) -> None:
            nonlocal last_reported_percent
            accepted_count = sum(len(items) for items in assertions_by_passage.values())
            rejected_count = sum(rejected_by_passage.values())
            llm_validation_rate = (
                llm_valid_assertions / llm_raw_candidates
                if llm_raw_candidates
                else 0.0
            )
            llm_addition_rate = (
                llm_added_assertions / llm_valid_assertions
                if llm_valid_assertions
                else 0.0
            )
            top_rejection_reasons = dict(llm_rejection_reasons.most_common(8))
            elapsed = max(0.001, time.perf_counter() - started)
            rate = finalized / elapsed * 60.0
            remaining = max(0, total - finalized)
            eta = remaining / max(rate / 60.0, 1e-9)
            percent = int(finalized * 100 / max(1, total))
            checkpoint.update(
                stage="extraction",
                extraction_mode=mode,
                extraction_completed=finalized,
                extraction_total=total,
                extraction_cache_hits=cache_hits,
                extraction_rule_only=len(rule_only_ids),
                extraction_llm_selected=len(selected),
                extraction_llm_completed=llm_completed,
                extraction_batches_total=len(batches),
                extraction_batches_completed=batch_completed,
                extraction_model_failures=model_failures,
                extraction_workers=self.settings.extraction_workers,
                accepted_assertions=accepted_count,
                rejected_assertions=rejected_count,
                extraction_rule_rejected=rule_rejected_total,
                extraction_llm_attempted_passages=llm_attempted_passages,
                extraction_llm_raw_candidates=llm_raw_candidates,
                extraction_llm_valid_assertions=llm_valid_assertions,
                extraction_llm_added_assertions=llm_added_assertions,
                extraction_llm_overlaps_rule=llm_overlaps_rule,
                extraction_llm_rejected=llm_rejected_total,
                extraction_llm_empty_passages=llm_empty_passages,
                extraction_legacy_rejected=legacy_rejected_total,
                extraction_llm_validation_rate=round(llm_validation_rate, 6),
                extraction_llm_addition_rate=round(llm_addition_rate, 6),
                extraction_llm_rejection_reasons=top_rejection_reasons,
                extraction_llm_rejection_samples=llm_rejection_samples[:5],
                extraction_passages_per_minute=round(rate, 3),
                extraction_eta_seconds=round(eta, 3),
            )
            should_emit = (
                force
                or finalized == total
                or percent >= last_reported_percent + progress_interval
            )
            if not should_emit:
                return
            last_reported_percent = percent
            await recorder.emit(
                "BUILD_ASSERTION",
                "running" if finalized < total else "succeeded",
                "EvidenceAssertion extraction in progress"
                if finalized < total
                else "EvidenceAssertion extraction completed",
                progress=finalized / max(1, total),
                metrics={
                    "mode": mode,
                    "completed": finalized,
                    "total": total,
                    "accepted": accepted_count,
                    "rejected": rejected_count,
                    "rule_rejected": rule_rejected_total,
                    "llm_attempted_passages": llm_attempted_passages,
                    "llm_raw_candidates": llm_raw_candidates,
                    "llm_valid": llm_valid_assertions,
                    "llm_added": llm_added_assertions,
                    "llm_overlaps_rule": llm_overlaps_rule,
                    "llm_rejected": llm_rejected_total,
                    "llm_empty_passages": llm_empty_passages,
                    "legacy_rejected": legacy_rejected_total,
                    "llm_validation_rate": round(llm_validation_rate, 4),
                    "llm_addition_rate": round(llm_addition_rate, 4),
                    "llm_rejection_reasons": top_rejection_reasons,
                    "llm_rejection_samples": llm_rejection_samples[:5],
                    "cache_hits": cache_hits,
                    "rule_only": len(rule_only_ids),
                    "llm_selected": len(selected),
                    "llm_completed": llm_completed,
                    "batches_completed": batch_completed,
                    "batches_total": len(batches),
                    "workers": self.settings.extraction_workers,
                    "batch_size": self.settings.extraction_batch_size,
                    "model_failures": model_failures,
                    "passages_per_minute": round(rate, 3),
                    "eta_seconds": round(eta, 3),
                },
            )

        await report_progress(force=True)

        if batches:
            semaphore = asyncio.Semaphore(self.settings.extraction_workers)

            async def process_batch(batch: list[Any]) -> tuple[list[Any], Any, float]:
                batch_started = time.perf_counter()
                async with semaphore:
                    inputs = [
                        (passage, entities, rule_assertions)
                        for _, passage, entities, rule_assertions, _, _, _ in batch
                    ]
                    try:
                        result = await self.extractor.extract_model_batch(inputs)
                    except RagError as exc:
                        return batch, exc, time.perf_counter() - batch_started
                    return batch, result, time.perf_counter() - batch_started

            tasks = [asyncio.create_task(process_batch(batch)) for batch in batches]
            try:
                for completed_task in asyncio.as_completed(tasks):
                    batch, result, _latency = await completed_task
                    batch_completed += 1
                    if isinstance(result, RagError):
                        model_attempted = False
                        model_failures += len(batch)
                        if not self.settings.allow_rule_extraction_fallback:
                            raise result
                        result_map: dict[
                            str,
                            tuple[list[EvidenceAssertion], list[dict[str, Any]]],
                        ] = {}
                    else:
                        model_attempted = True
                        result_map = result
                    for (
                        _,
                        passage,
                        entities,
                        rule_assertions,
                        rule_rejected,
                        priority,
                        reasons,
                    ) in batch:
                        model_assertions, model_rejected = result_map.get(
                            passage.passage_id,
                            ([], []),
                        )
                        accepted = self.extractor.merge_assertions(
                            rule_assertions,
                            model_assertions,
                        )
                        model_added_count, model_overlap_count = (
                            self.extractor.model_contribution_counts(
                                rule_assertions,
                                model_assertions,
                            )
                        )
                        save_result(
                            passage,
                            entities,
                            accepted,
                            rule_rejected_count=rule_rejected,
                            priority=priority,
                            priority_reasons=reasons,
                            rule_count=len(rule_assertions),
                            model_assertions=model_assertions,
                            model_rejected=model_rejected,
                            model_added_count=model_added_count,
                            model_overlap_count=model_overlap_count,
                            model_attempted=model_attempted,
                        )
                        llm_completed += 1
                        finalized += 1
                    await report_progress()
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

        if finalized < total:
            # Defensive completion: this can only occur if a provider returned a
            # malformed partial batch and fallback was enabled.
            for item in selected:
                _, passage, entities, rule_assertions, rule_rejected, priority, reasons = item
                if passage.passage_id in assertions_by_passage:
                    continue
                save_result(
                    passage,
                    entities,
                    rule_assertions,
                    rule_rejected_count=rule_rejected,
                    priority=priority,
                    priority_reasons=reasons,
                    rule_count=len(rule_assertions),
                )
                finalized += 1
                model_failures += 1

        await report_progress(force=True)
        assertions = [
            assertion
            for passage in passages
            for assertion in assertions_by_passage.get(passage.passage_id, [])
        ]
        rejected = sum(rejected_by_passage.values())
        return entities_by_passage, assertions, rejected

    def _quality_gate(
        self,
        *,
        sources: Sequence[SourceDocument],
        passages: Sequence[Passage],
        vector_count: int,
        sparse_vector_count: int,
        fts_count: int,
        assertions: Sequence[Any],
        counts: dict[str, int],
        llamaindex_stats: dict[str, int] | None = None,
    ) -> BuildQualityGate:
        unique_hashes = {passage.content_hash for passage in passages}
        duplicate_rate = 1.0 - len(unique_hashes) / max(1, len(passages))
        empty = sum(1 for passage in passages if not passage.text.strip())
        passage_by_id = {passage.passage_id: passage for passage in passages}
        grounded_count = 0
        for assertion in assertions:
            passage = passage_by_id.get(assertion.passage_id)
            if not passage:
                continue
            if (
                0 <= assertion.evidence_char_start < assertion.evidence_char_end
                <= len(passage.text)
                and passage.text[
                    assertion.evidence_char_start : assertion.evidence_char_end
                ]
                == assertion.evidence_text
            ):
                grounded_count += 1
        grounding_rate = grounded_count / len(assertions) if assertions else 1.0
        orphan_graph_edges = sum(
            counts.get(name, 0)
            for name in (
                "orphan_assertions",
                "orphan_assertion_entities",
                "orphan_passage_entities",
            )
        )
        binding_count = counts.get("assertion_binding_count", 0)
        assertions_without_bindings = counts.get("assertions_without_bindings", 0)
        invalid_binding_count = counts.get("invalid_binding_roles", 0)
        binding_coverage = (
            (len(assertions) - assertions_without_bindings) / len(assertions)
            if assertions
            else 1.0
        )
        llamaindex_stats = llamaindex_stats or {"nodes": 0, "relations": 0, "available": 0}
        checks = {
            "sources_present": bool(sources),
            "passages_present": bool(passages),
            "empty_passages_zero": empty == 0,
            # Compatibility alias retained for existing dashboards/tests.
            "vector_count_matches": vector_count == len(passages),
            "dense_vector_count_matches": vector_count == len(passages),
            "sparse_vector_count_matches": sparse_vector_count
            == (len(passages) if self.settings.embedding_sparse_enabled else 0),
            "fts_count_matches": fts_count == len(passages)
            and counts.get("fts_count") == len(passages),
            "passage_version_count_matches": counts.get("passage_version_count") == len(passages),
            "assertion_count_matches": counts.get("assertion_count") == len(assertions),
            "assertions_grounded": grounding_rate == 1.0,
            "orphan_graph_edges_zero": orphan_graph_edges == 0,
            "assertion_bindings_complete": assertions_without_bindings == 0,
            "assertion_binding_roles_valid": invalid_binding_count == 0,
            "llamaindex_projection_valid": (
                not self.settings.llamaindex_enabled
                or (
                    not self.settings.llamaindex_required
                    and not bool(llamaindex_stats.get("available"))
                )
                or (
                    bool(llamaindex_stats.get("available"))
                    and llamaindex_stats.get("nodes", 0) >= len(passages) + len(sources)
                    and llamaindex_stats.get("relations", 0) >= len(passages)
                )
            ),
            "single_passage_index": self.settings.qdrant_collection == "eeg_passages",
            "versions_complete": bool(self.embedding_client.version and SCHEMA_VERSION),
        }
        warnings: list[str] = []
        if duplicate_rate > 0.25:
            warnings.append("HIGH_PASSAGE_DUPLICATE_RATE")
        status = "passed" if all(checks.values()) else "failed"
        return BuildQualityGate(
            status=status,
            source_count=len(sources),
            parsed_source_count=len(sources),
            passage_count=len(passages),
            duplicate_rate=duplicate_rate,
            empty_passages=empty,
            vector_count=vector_count,
            dense_vector_count=vector_count,
            sparse_vector_count=sparse_vector_count,
            fts_count=fts_count,
            page_locator_coverage=(
                sum(1 for passage in passages if passage.page_start is not None)
                / max(1, len(passages))
            ),
            assertion_count=len(assertions),
            assertion_grounding_rate=grounding_rate,
            orphan_graph_edges=orphan_graph_edges,
            assertion_binding_count=binding_count,
            assertion_binding_coverage=binding_coverage,
            invalid_binding_count=invalid_binding_count,
            llamaindex_node_count=int(llamaindex_stats.get("nodes", 0)),
            llamaindex_relation_count=int(llamaindex_stats.get("relations", 0)),
            production_index_valid=(
                checks["single_passage_index"]
                and checks["dense_vector_count_matches"]
                and checks["sparse_vector_count_matches"]
            ),
            checks=checks,
            warnings=warnings,
        )

    def _balanced_rerank_pool(
        self,
        candidates: Sequence[SearchCandidate],
        *,
        pool_size: int,
        query_variants: Sequence[Any],
        requested_aspects: Sequence[Any],
    ) -> tuple[list[SearchCandidate], dict[str, Any]]:
        """Build a finite rerank pool with explicit per-aspect representation."""

        if pool_size <= 0 or not candidates:
            return [], {"pool_size": 0, "reason_counts": {}}
        if len(candidates) <= pool_size:
            return list(candidates), {
                "pool_size": len(candidates),
                "reason_counts": {"all_candidates": len(candidates)},
            }

        variant_source_by_text = {
            " ".join(str(variant.text).casefold().split()): str(variant.source)
            for variant in query_variants
        }
        primary_values = self._primary_aspect_values(requested_aspects)
        context_values = self._context_aspect_values(requested_aspects)
        selected: list[SearchCandidate] = []
        selected_ids: set[str] = set()
        source_counts: dict[str, int] = {}
        reason_counts: Counter[str] = Counter()
        soft_source_cap = max(2, min(4, self.settings.max_passages_per_source + 1))

        def hits(candidate: SearchCandidate) -> list[dict[str, Any]]:
            raw = candidate.metadata.get("query_variant_hits", [])
            return [item for item in raw if isinstance(item, dict)]

        def target_hits(candidate: SearchCandidate) -> set[str]:
            raw = candidate.metadata.get("query_signal_target_hits", [])
            if not isinstance(raw, (list, tuple, set)):
                return set()
            return {str(value) for value in raw}

        def best_rank(
            candidate: SearchCandidate,
            *,
            aspect: str | None = None,
            variant_source: str | None = None,
        ) -> int:
            ranks: list[int] = []
            for item in hits(candidate):
                if aspect is not None and str(item.get("aspect") or "") != aspect:
                    continue
                if variant_source is not None:
                    variant_text = " ".join(str(item.get("variant") or "").casefold().split())
                    if variant_source_by_text.get(variant_text) != variant_source:
                        continue
                try:
                    ranks.append(int(item.get("rank") or 10**9))
                except (TypeError, ValueError):
                    continue
            return min(ranks) if ranks else 10**9

        def group(
            *,
            aspect: str | None = None,
            variant_source: str | None = None,
        ) -> list[SearchCandidate]:
            members = [
                candidate
                for candidate in candidates
                if best_rank(
                    candidate,
                    aspect=aspect,
                    variant_source=variant_source,
                ) < 10**9
            ]
            return sorted(
                members,
                key=lambda candidate: (
                    best_rank(candidate, aspect=aspect, variant_source=variant_source),
                    -candidate.rrf_score,
                    candidate.passage_id,
                ),
            )

        def add_members(
            members: Sequence[SearchCandidate],
            quota: int,
            reason: str,
        ) -> None:
            added = 0
            for candidate in members:
                if len(selected) >= pool_size or added >= quota:
                    break
                if candidate.passage_id in selected_ids:
                    continue
                if source_counts.get(candidate.source_id, 0) >= soft_source_cap:
                    continue
                item = candidate.model_copy(deep=True)
                existing_reasons = list(item.metadata.get("rerank_pool_reasons", []))
                item.metadata = {
                    **item.metadata,
                    "rerank_pool_reasons": [*existing_reasons, reason],
                }
                selected.append(item)
                selected_ids.add(item.passage_id)
                source_counts[item.source_id] = source_counts.get(item.source_id, 0) + 1
                reason_counts[reason] += 1
                added += 1

        # Protect explicit EEG targets before generic aspect/variant quotas. Fast
        # retrieval may intentionally omit the COMPONENT query variant under a
        # two-variant budget, but retrieval.py annotates the actual target hits
        # (for example P300, N200, theta, alpha) on each fused candidate. Reserve
        # one rerank slot per requested target so final directness policy can
        # compare it against high-scoring off-target passages instead of receiving
        # an already-truncated pool. This is reservation, not filtering.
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
            target_members = [
                candidate
                for candidate in candidates
                if target in target_hits(candidate)
            ]
            target_members.sort(
                key=lambda candidate: (-candidate.rrf_score, candidate.passage_id)
            )
            add_members(target_members, 1, f"query_target:{target}")

        primary_quota = min(8, max(5, pool_size // max(2, len(primary_values) + 1)))
        context_quota = min(4, max(2, pool_size // max(5, len(context_values) * 3 or 5)))
        for value in primary_values:
            add_members(group(aspect=value), primary_quota, f"primary_aspect:{value}")
        for value in context_values:
            add_members(group(aspect=value), context_quota, f"context_aspect:{value}")
        add_members(group(variant_source="original"), min(4, pool_size), "variant:original")
        add_members(group(variant_source="canonical"), min(2, pool_size), "variant:canonical")

        # Conditional GraphRAG is intentionally small. Reserve a few rerank slots
        # for graph-supported passages so a useful graph expansion cannot be
        # discarded before the reranker has a chance to compare it with Hybrid.
        graph_members = sorted(
            [candidate for candidate in candidates if "graph" in candidate.retrieval_sources],
            key=lambda candidate: (
                -candidate.graph_score,
                -candidate.rrf_score,
                candidate.passage_id,
            ),
        )
        graph_quota = min(len(graph_members), max(2, min(4, pool_size // 5)))
        if graph_quota:
            add_members(graph_members, graph_quota, "conditional_graph")

        # Fill by fused rank under the soft source cap, then relax only if needed.
        add_members(candidates, pool_size, "rrf_fill")
        if len(selected) < pool_size:
            for candidate in candidates:
                if len(selected) >= pool_size:
                    break
                if candidate.passage_id in selected_ids:
                    continue
                item = candidate.model_copy(deep=True)
                item.metadata = {
                    **item.metadata,
                    "rerank_pool_reasons": [
                        *list(item.metadata.get("rerank_pool_reasons", [])),
                        "rrf_relaxed_fill",
                    ],
                }
                selected.append(item)
                selected_ids.add(item.passage_id)
                reason_counts["rrf_relaxed_fill"] += 1

        return selected[:pool_size], {
            "pool_size": min(pool_size, len(selected)),
            "soft_source_cap": soft_source_cap,
            "primary_aspects": primary_values,
            "context_aspects": context_values,
            "reason_counts": dict(reason_counts),
            "unique_sources": len({item.source_id for item in selected[:pool_size]}),
        }

    @staticmethod
    def _candidate_relevance_score(candidate: SearchCandidate) -> float:
        """Return the final comparable relevance score for deterministic ordering."""

        if candidate.rerank_score is not None:
            return float(candidate.rerank_score)
        return float(candidate.rrf_score)

    @staticmethod
    def _candidate_aspect_hit_values(candidate: SearchCandidate) -> set[str]:
        """Use v5 relation-validated aspect hits when available."""

        metadata = candidate.metadata or {}
        if "directness_effective_aspect_hits" in metadata:
            raw = metadata.get("directness_effective_aspect_hits", [])
            if isinstance(raw, (list, tuple, set)):
                return {str(value) for value in raw}
        if "directness_evidence_aspect_hits" in metadata:
            raw = metadata.get("directness_evidence_aspect_hits", [])
            if isinstance(raw, (list, tuple, set)):
                return {str(value) for value in raw}
        values: set[str] = set()
        for key in ("aspect_hits", "directness_source_aspect_hits"):
            raw = metadata.get(key, [])
            if isinstance(raw, (list, tuple, set)):
                values.update(str(value) for value in raw)
        return values

    @staticmethod
    def _candidate_source_aspect_hit_values(candidate: SearchCandidate) -> set[str]:
        raw = (candidate.metadata or {}).get("directness_source_aspect_hits", [])
        if isinstance(raw, (list, tuple, set)):
            return {str(value) for value in raw}
        return set()

    @staticmethod
    def _candidate_passage_aspect_hit_values(candidate: SearchCandidate) -> set[str]:
        raw = (candidate.metadata or {}).get("directness_passage_aspect_hits", [])
        if isinstance(raw, (list, tuple, set)):
            return {str(value) for value in raw}
        return set()

    @staticmethod
    def _candidate_query_target_match(candidate: SearchCandidate) -> bool:
        """Return whether the candidate is aligned to the query target.

        v7 candidates carry an explicit boolean. Older candidates remain
        compatible: when no target was requested they are aligned; otherwise a
        title/source/passage target match is required.
        """

        metadata = candidate.metadata or {}
        explicit = metadata.get("directness_query_target_match")
        if isinstance(explicit, bool):
            return explicit
        targets = metadata.get("directness_target_entities", [])
        if not isinstance(targets, (list, tuple, set)) or not targets:
            return True
        return bool(
            metadata.get("directness_title_target_match")
            or metadata.get("directness_abstract_target_match")
            or metadata.get("directness_passage_target_match")
        )

    @staticmethod
    def _candidate_raw_aspect_hit_values(candidate: SearchCandidate) -> set[str]:
        metadata = candidate.metadata or {}
        raw = metadata.get("directness_evidence_aspect_hits", [])
        if isinstance(raw, (list, tuple, set)):
            return {str(value) for value in raw}
        return RagService._candidate_aspect_hit_values(candidate)

    @staticmethod
    def _candidate_target_bound_aspect_values(candidate: SearchCandidate) -> set[str]:
        metadata = candidate.metadata or {}
        raw = metadata.get("directness_target_bound_aspects", [])
        if isinstance(raw, (list, tuple, set)) and raw:
            return {str(value) for value in raw}
        return {
            QueryAspect.COMPONENT.value,
            QueryAspect.TIME_WINDOW.value,
            QueryAspect.TOPOGRAPHY.value,
            QueryAspect.PARADIGM.value,
            QueryAspect.CONDITION.value,
            QueryAspect.MEASUREMENT.value,
            QueryAspect.COGNITIVE_INTERPRETATION.value,
            QueryAspect.DIRECT_SUPPORT.value,
            QueryAspect.SINGLE_SUBJECT_LIMITATION.value,
        }

    @classmethod
    def _candidate_aspect_coverage_value(
        cls,
        candidate: SearchCandidate,
        aspect_value: str,
    ) -> float:
        """Return 0, 0.5, or 1.0 coverage for a selected candidate.

        Condition is special: title/abstract support is weak (0.5), while a
        direct condition expression in the selected passage is strong (1.0).
        Other aspects retain binary evidence coverage.
        """

        metadata = candidate.metadata or {}
        if (
            aspect_value in cls._candidate_target_bound_aspect_values(candidate)
            and not cls._candidate_query_target_match(candidate)
        ):
            return 0.0
        if aspect_value == QueryAspect.CONDITION.value:
            explicit = metadata.get("directness_condition_coverage")
            if isinstance(explicit, (int, float)):
                return max(0.0, min(1.0, float(explicit)))
            if aspect_value in cls._candidate_passage_aspect_hit_values(candidate):
                return 1.0
            if aspect_value in cls._candidate_source_aspect_hit_values(candidate):
                return 0.5
            # Backward compatibility for candidates created before v6.
            raw = metadata.get("aspect_hits", [])
            if isinstance(raw, (list, tuple, set)) and aspect_value in {str(v) for v in raw}:
                return 1.0
            return 0.0
        return 1.0 if aspect_value in cls._candidate_aspect_hit_values(candidate) else 0.0

    @classmethod
    def _selected_aspect_coverage(
        cls,
        candidates: Sequence[SearchCandidate],
        requested_aspects: Sequence[Any],
    ) -> dict[str, float]:
        return {
            getattr(aspect, "value", str(aspect)): max(
                (
                    cls._candidate_aspect_coverage_value(
                        candidate, getattr(aspect, "value", str(aspect))
                    )
                    for candidate in candidates
                ),
                default=0.0,
            )
            for aspect in requested_aspects
        }

    @classmethod
    def _selected_raw_aspect_coverage(
        cls,
        candidates: Sequence[SearchCandidate],
        requested_aspects: Sequence[Any],
    ) -> dict[str, float]:
        """Coverage before target-alignment filtering, used only for diagnostics."""

        result: dict[str, float] = {}
        for aspect in requested_aspects:
            value = getattr(aspect, "value", str(aspect))
            coverages: list[float] = []
            for candidate in candidates:
                metadata = candidate.metadata or {}
                if value == QueryAspect.CONDITION.value:
                    explicit = metadata.get("directness_raw_condition_coverage")
                    if isinstance(explicit, (int, float)):
                        coverages.append(max(0.0, min(1.0, float(explicit))))
                    elif value in cls._candidate_raw_aspect_hit_values(candidate):
                        coverages.append(1.0)
                    else:
                        coverages.append(0.0)
                else:
                    coverages.append(
                        1.0
                        if value in cls._candidate_raw_aspect_hit_values(candidate)
                        else 0.0
                    )
            result[value] = max(coverages, default=0.0)
        return result

    @staticmethod
    def _requested_aspect_values(requested_aspects: Sequence[Any]) -> list[str]:
        return [getattr(aspect, "value", str(aspect)) for aspect in requested_aspects]

    @classmethod
    def _primary_aspect_values(cls, requested_aspects: Sequence[Any]) -> list[str]:
        values = cls._requested_aspect_values(requested_aspects)
        context = {
            QueryAspect.COMPONENT.value,
            QueryAspect.CONDITION.value,
            QueryAspect.PARADIGM.value,
        }
        primary = [value for value in values if value not in context]
        if not primary:
            primary = [
                value
                for value in values
                if value != QueryAspect.COMPONENT.value
            ]
        return primary

    @classmethod
    def _context_aspect_values(cls, requested_aspects: Sequence[Any]) -> list[str]:
        values = cls._requested_aspect_values(requested_aspects)
        primary = set(cls._primary_aspect_values(requested_aspects))
        return [value for value in values if value not in primary]

    @classmethod
    def _critical_aspect_values(cls, requested_aspects: Sequence[Any]) -> list[str]:
        """Backward-compatible alias for the actual primary answer aspects."""

        return cls._primary_aspect_values(requested_aspects)

    def _aspect_first_sort_key(
        self,
        candidate: SearchCandidate,
        requested_aspects: Sequence[Any],
    ) -> tuple[Any, ...]:
        requested_values = self._requested_aspect_values(requested_aspects)
        primary_values = self._primary_aspect_values(requested_aspects)
        context_values = self._context_aspect_values(requested_aspects)
        hits = self._candidate_aspect_hit_values(candidate)
        primary_hit_count = sum(value in hits for value in primary_values)
        context_coverages = [
            self._candidate_aspect_coverage_value(candidate, value)
            for value in context_values
        ]
        context_hit_count = sum(value > 0.0 for value in context_coverages)
        context_coverage_sum = sum(context_coverages)
        requested_hit_count = sum(
            self._candidate_aspect_coverage_value(candidate, value) > 0.0
            for value in requested_values
        )
        full_primary = int(
            not primary_values or primary_hit_count == len(primary_values)
        )
        unrequested_focus = int(
            any(
                str(penalty).startswith("unrequested_primary_focus:")
                for penalty in candidate.metadata.get("directness_penalties", [])
            )
        )
        target_match = int(self._candidate_query_target_match(candidate))
        return (
            -target_match,
            -full_primary,
            -primary_hit_count,
            unrequested_focus,
            -context_coverage_sum,
            -context_hit_count,
            -requested_hit_count,
            -self._candidate_relevance_score(candidate),
            candidate.passage_id,
        )

    def _prioritize_requested_aspects(
        self,
        candidates: Sequence[SearchCandidate],
        requested_aspects: Sequence[Any],
    ) -> list[SearchCandidate]:
        """Prioritize primary answer aspects before contextual dimensions."""

        if (
            not candidates
            or not requested_aspects
            or not getattr(self.settings, "directness_aspect_first_enabled", True)
        ):
            return list(candidates)

        ordered = sorted(
            candidates,
            key=lambda candidate: self._aspect_first_sort_key(
                candidate, requested_aspects
            ),
        )
        requested_values = self._requested_aspect_values(requested_aspects)
        primary_values = self._primary_aspect_values(requested_aspects)
        context_values = self._context_aspect_values(requested_aspects)
        for candidate in ordered:
            hits = self._candidate_aspect_hit_values(candidate)
            primary_hits = [value for value in primary_values if value in hits]
            context_hits = [
                value
                for value in context_values
                if self._candidate_aspect_coverage_value(candidate, value) > 0.0
            ]
            context_coverage = {
                value: self._candidate_aspect_coverage_value(candidate, value)
                for value in context_values
            }
            requested_hits = [
                value
                for value in requested_values
                if self._candidate_aspect_coverage_value(candidate, value) > 0.0
            ]
            candidate.metadata = {
                **candidate.metadata,
                "aspect_first_requested_aspects": requested_values,
                "aspect_first_query_target_match": self._candidate_query_target_match(candidate),
                "aspect_first_target_alignment_level": candidate.metadata.get(
                    "directness_target_alignment_level", "unknown"
                ),
                "aspect_first_effective_aspect_hits": sorted(hits),
                "aspect_first_primary_aspects": primary_values,
                "aspect_first_context_aspects": context_values,
                "aspect_first_requested_hits": requested_hits,
                "aspect_first_primary_hits": primary_hits,
                "aspect_first_context_hits": context_hits,
                "aspect_first_context_coverage": context_coverage,
                "aspect_first_full_primary_coverage": (
                    not primary_values or len(primary_hits) == len(primary_values)
                ),
                # Backward-compatible names.
                "aspect_first_critical_aspects": primary_values,
                "aspect_first_critical_hits": primary_hits,
                "aspect_first_full_critical_coverage": (
                    not primary_values or len(primary_hits) == len(primary_values)
                ),
            }
        return ordered

    def _source_diverse(
        self,
        candidates: Sequence[SearchCandidate],
        top_k: int,
    ) -> list[SearchCandidate]:
        """Apply a strict per-source cap and prefer a minimum number of sources.

        This is query-time post-processing only. It never mutates the corpus, vector
        index, or GraphRAG files. If the corpus cannot satisfy the configured strict
        source cap, fewer than ``top_k`` passages are returned instead of silently
        reintroducing duplicate sources.
        """

        ordered = sorted(
            candidates,
            key=self._candidate_relevance_score,
            reverse=True,
        )
        if not ordered or top_k <= 0:
            return []

        selected: list[SearchCandidate] = []
        selected_ids: set[str] = set()
        source_counts: dict[str, int] = {}
        unique_target = min(top_k, self.settings.min_unique_sources)

        # First establish source breadth.
        for candidate in ordered:
            if len(source_counts) >= unique_target:
                break
            if candidate.passage_id in selected_ids:
                continue
            if candidate.source_id in source_counts:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.passage_id)
            source_counts[candidate.source_id] = 1
            if len(selected) >= top_k:
                break

        # Then fill by relevance while respecting the hard per-source cap.
        for candidate in ordered:
            if len(selected) >= top_k:
                break
            if candidate.passage_id in selected_ids:
                continue
            count = source_counts.get(candidate.source_id, 0)
            if count >= self.settings.max_passages_per_source:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.passage_id)
            source_counts[candidate.source_id] = count + 1

        return sorted(
            selected,
            key=self._candidate_relevance_score,
            reverse=True,
        )[:top_k]

    def _aspect_aware_diverse(
        self,
        candidates: Sequence[SearchCandidate],
        top_k: int,
        requested_aspects: Sequence[Any],
    ) -> list[SearchCandidate]:
        """Select primary-aspect evidence first while enforcing source diversity.

        Condition/component/paradigm are contextual when the query asks a more
        substantive question such as cognitive interpretation. They cannot reserve
        a public result slot ahead of evidence that directly answers that question.
        """

        if not self.settings.llamaindex_aspect_coverage_enabled or not requested_aspects:
            return self._source_diverse(candidates, top_k)
        if not candidates or top_k <= 0:
            return []

        ordered = self._prioritize_requested_aspects(candidates, requested_aspects)
        selected: list[SearchCandidate] = []
        selected_ids: set[str] = set()
        source_counts: dict[str, int] = {}
        unique_target = min(top_k, self.settings.min_unique_sources)

        # Establish source breadth without abandoning aspect-first order.
        for candidate in ordered:
            if len(selected) >= top_k or len(source_counts) >= unique_target:
                break
            if candidate.passage_id in selected_ids or candidate.source_id in source_counts:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.passage_id)
            source_counts[candidate.source_id] = 1

        # Fill remaining slots in the same primary-aspect order.
        for candidate in ordered:
            if len(selected) >= top_k:
                break
            if candidate.passage_id in selected_ids:
                continue
            count = source_counts.get(candidate.source_id, 0)
            if count >= self.settings.max_passages_per_source:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.passage_id)
            source_counts[candidate.source_id] = count + 1

        return sorted(
            selected,
            key=lambda candidate: self._aspect_first_sort_key(
                candidate, requested_aspects
            ),
        )[:top_k]


    def _relevance_gate(
        self,
        candidates: Sequence[SearchCandidate],
        *,
        route: QueryRoute,
        degraded_components: Sequence[str],
    ) -> tuple[list[SearchCandidate], list[str]]:
        """Reject forced evidence when the available relevance signal is too weak.

        When the model reranker is unavailable, the deterministic fallback must have
        actual lexical support after alias expansion. RRF rank alone is not evidence of
        relevance because every dense search returns a nearest neighbour, even for an
        unrelated query. Model reranker scores use a separate configurable threshold.
        """

        if route is QueryRoute.OUT_OF_DOMAIN or not candidates:
            return list(candidates), []

        del degraded_components
        using_rule_fallback = any(
            "rule_lexical_score" in candidate.metadata for candidate in candidates
        )
        accepted: list[SearchCandidate] = []
        for candidate in candidates:
            if using_rule_fallback:
                lexical = float(candidate.metadata.get("rule_lexical_score", 0.0))
                if lexical >= self.settings.rule_rerank_min_lexical_coverage:
                    accepted.append(candidate)
            elif (
                candidate.rerank_score is not None
                and candidate.rerank_score >= self.settings.model_rerank_min_score
            ):
                accepted.append(candidate)

        if accepted:
            return accepted, []
        return [], [ErrorCode.LOW_RELEVANCE.value]

    def _passage_evidence(self, candidate: Any, passage: Passage) -> PassageEvidence:
        if passage.page_start is not None:
            locator = (
                f"page {passage.page_start}"
                if passage.page_end in {None, passage.page_start}
                else f"pages {passage.page_start}-{passage.page_end}"
            )
        elif passage.section_title:
            locator = f"section {passage.section_title}; passage {passage.passage_id}"
        else:
            locator = f"passage {passage.passage_id}"
        return PassageEvidence(
            passage_id=passage.passage_id,
            source_id=passage.source_id,
            text=passage.text,
            section_title=passage.section_title,
            page_start=passage.page_start,
            page_end=passage.page_end,
            retrieval_sources=candidate.retrieval_sources,
            dense_score=candidate.dense_score,
            bge_sparse_score=candidate.bge_sparse_score,
            fts_score=candidate.fts_score,
            sparse_score=candidate.sparse_score,
            fusion_score=candidate.rrf_score,
            rerank_score=candidate.rerank_score,
            source_location=locator,
            evidence_role=EvidenceRole(
                str(candidate.metadata.get("evidence_role") or "background")
            ),
            aspect_hits=[
                QueryAspect(value)
                for value in candidate.metadata.get("aspect_hits", [])
                if value in {item.value for item in QueryAspect}
            ],
            metadata={**passage.metadata, **candidate.metadata},
        )

    async def _zotero_list_items(self, collection_key: str | None) -> list[dict[str, Any]]:
        base = self._zotero_library_path()
        path = (
            f"{base}/collections/{collection_key}/items/top"
            if collection_key
            else f"{base}/items/top"
        )
        return await self._zotero_paginated(path)

    async def _zotero_children(self, item_key: str) -> list[dict[str, Any]]:
        if not item_key:
            raise RagError(ErrorCode.ZOTERO_ITEM_UNAVAILABLE, "Zotero item key is missing")
        path = f"{self._zotero_library_path()}/items/{item_key}/children"
        return await self._zotero_paginated(path)

    async def _zotero_paginated(self, path: str) -> list[dict[str, Any]]:
        headers = self._zotero_headers()
        results: list[dict[str, Any]] = []
        start = 0
        while True:
            try:
                async with httpx.AsyncClient(
                    timeout=self.settings.zotero_timeout_seconds
                ) as client:
                    response = await client.get(
                        f"{self.settings.zotero_api_base_url}{path}",
                        headers=headers,
                        params={
                            "format": "json",
                            "limit": self.settings.zotero_page_size,
                            "start": start,
                        },
                    )
                if response.status_code in {401, 403}:
                    raise RagError(ErrorCode.ZOTERO_AUTH_FAILED, "Zotero authentication failed")
                response.raise_for_status()
                page = response.json()
            except RagError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                raise RagError(
                    ErrorCode.ZOTERO_SYNC_FAILED,
                    "Zotero API request failed",
                    retryable=True,
                ) from exc
            if not isinstance(page, list):
                raise RagError(ErrorCode.ZOTERO_SYNC_FAILED, "Zotero returned invalid item data")
            typed_page = [item for item in page if isinstance(item, dict)]
            results.extend(typed_page)
            if len(typed_page) < self.settings.zotero_page_size:
                break
            start += len(typed_page)
        return results

    async def _zotero_download_attachment(self, attachment_key: str) -> tuple[bytes, str]:
        if not attachment_key:
            raise RagError(ErrorCode.ZOTERO_DOWNLOAD_FAILED, "Zotero attachment key is missing")
        url = (
            f"{self.settings.zotero_api_base_url}{self._zotero_library_path()}"
            f"/items/{attachment_key}/file"
        )
        file_descriptor, temp_name = tempfile.mkstemp(
            prefix=f"zotero_{attachment_key}_",
            suffix=".part",
            dir=self.settings.resolved_temp_dir,
        )
        os.close(file_descriptor)
        temp_path = Path(temp_name)
        try:
            try:
                async with httpx.AsyncClient(
                    timeout=self.settings.zotero_timeout_seconds,
                    follow_redirects=True,
                ) as client:
                    async with client.stream(
                        "GET",
                        url,
                        headers=self._zotero_headers(),
                    ) as response:
                        if response.status_code in {401, 403}:
                            raise RagError(
                                ErrorCode.ZOTERO_AUTH_FAILED,
                                "Zotero authentication failed",
                            )
                        if response.status_code == 404:
                            raise RagError(
                                ErrorCode.ZOTERO_ITEM_UNAVAILABLE,
                                "Zotero attachment is unavailable",
                            )
                        response.raise_for_status()
                        content_type = (
                            response.headers.get("content-type", "")
                            .split(";")[0]
                            .strip()
                        )
                        total = 0
                        with temp_path.open("wb") as handle:
                            async for chunk in response.aiter_bytes():
                                total += len(chunk)
                                if total > self.settings.max_source_bytes:
                                    raise RagError(
                                        ErrorCode.ZOTERO_ATTACHMENT_INVALID,
                                        "Zotero PDF exceeds size limit",
                                    )
                                handle.write(chunk)
                        disposition = response.headers.get("content-disposition", "")
            except RagError:
                raise
            except httpx.HTTPError as exc:
                raise RagError(
                    ErrorCode.ZOTERO_DOWNLOAD_FAILED,
                    "Zotero PDF download failed",
                    retryable=True,
                ) from exc
            data = temp_path.read_bytes()
            validate_pdf_bytes(
                data,
                error_code=ErrorCode.ZOTERO_ATTACHMENT_INVALID,
            )
            if content_type and content_type not in {
                "application/pdf",
                "application/octet-stream",
            }:
                raise RagError(
                    ErrorCode.ZOTERO_ATTACHMENT_INVALID,
                    "Zotero attachment MIME is invalid",
                )
            filename_match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition, re.I)
            filename = filename_match.group(1) if filename_match else f"{attachment_key}.pdf"
            filename = Path(filename).name
            if not filename.lower().endswith(".pdf"):
                filename += ".pdf"
            return data, filename
        finally:
            temp_path.unlink(missing_ok=True)

    def _zotero_library_path(self) -> str:
        if not self.settings.zotero_library_type or not self.settings.zotero_library_id:
            raise RagError(ErrorCode.ZOTERO_CONFIG_MISSING, "Zotero library is not configured")
        plural = "users" if self.settings.zotero_library_type == "user" else "groups"
        return f"/{plural}/{self.settings.zotero_library_id}"

    def _zotero_headers(self) -> dict[str, str]:
        if not self.settings.zotero_api_key:
            raise RagError(ErrorCode.ZOTERO_CONFIG_MISSING, "Zotero API key is not configured")
        return {
            "Zotero-API-Key": self.settings.zotero_api_key.get_secret_value(),
            "Zotero-API-Version": "3",
        }

    @staticmethod
    def _is_zotero_pdf_attachment(item: dict[str, Any]) -> bool:
        data = item.get("data") if isinstance(item, dict) else None
        if not isinstance(data, dict) or data.get("itemType") != "attachment":
            return False
        content_type = str(data.get("contentType") or "").lower()
        filename = str(data.get("filename") or "").lower()
        link_mode = str(data.get("linkMode") or "")
        is_pdf = (
            content_type == "application/pdf"
            or filename.endswith(".pdf")
        )
        # Zotero stored attachments:
        # imported_file  : uploaded/stored PDF
        # imported_url   : URL imported PDF but managed by Zotero
        # linked_file    : local path only, unavailable through Web API
        return is_pdf and link_mode in {"imported_file", "imported_url"}

    @staticmethod
    def _metadata_for_path(metadata: dict[str, Any], path: Path) -> dict[str, Any]:
        by_path = metadata.get("by_path")
        merged = {key: value for key, value in metadata.items() if key != "by_path"}
        if isinstance(by_path, dict):
            selected = by_path.get(str(path)) or by_path.get(path.name)
            if isinstance(selected, dict):
                merged.update(selected)
        return merged

    @staticmethod
    def _source_id(mode: ImportMode, content_hash: str, metadata: dict[str, Any]) -> str:
        if mode is ImportMode.ZOTERO_PDF:
            material = ":".join(
                [
                    str(metadata.get("zotero_library_id") or ""),
                    str(metadata.get("zotero_item_key") or ""),
                    str(metadata.get("zotero_attachment_key") or ""),
                    str(metadata.get("zotero_attachment_version") or ""),
                    content_hash,
                ]
            )
            return f"src_zot_{hashlib.sha256(material.encode()).hexdigest()[:28]}"
        return f"src_{mode.value}_{content_hash[:28]}"

    @staticmethod
    def _source_version(mode: ImportMode, content_hash: str, metadata: dict[str, Any]) -> str:
        if mode is ImportMode.ZOTERO_PDF:
            return str(metadata.get("zotero_attachment_version") or content_hash[:12])
        return content_hash[:12]

    @staticmethod
    def _version(prefix: str) -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_v{timestamp}_{uuid.uuid4().hex[:6]}"

    @staticmethod
    def _import_summary(
        results: list[ImportItemResult],
        recorder: OperationRecorder,
    ) -> ImportResult:
        counts = {
            status: sum(1 for item in results if item.status == status)
            for status in ("success", "updated", "unchanged", "skipped", "failed")
        }
        failed = counts["failed"]
        completed = counts["success"] + counts["updated"] + counts["unchanged"]
        status = "succeeded" if failed == 0 else ("partial" if completed else "failed")
        return ImportResult(
            operation_id=recorder.operation_id,
            status=status,
            items=results,
            success=counts["success"],
            updated=counts["updated"],
            unchanged=counts["unchanged"],
            skipped=counts["skipped"],
            failed=failed,
            passage_count=sum(item.passage_count for item in results),
            process_dir=str(recorder.process_dir),
        )

    @staticmethod
    def _parse_filters(
        filters: RetrievalFilters | dict[str, Any] | None,
    ) -> RetrievalFilters | None:
        if filters is None or isinstance(filters, RetrievalFilters):
            return filters
        try:
            return RetrievalFilters.model_validate(filters)
        except ValidationError as exc:
            raise RagError(ErrorCode.CONTEXT_INVALID, "filters contain unsupported fields") from exc

    @staticmethod
    def _parse_context(
        context: RunAnalysisContext | dict[str, Any] | None,
    ) -> RunAnalysisContext | None:
        if context is None or isinstance(context, RunAnalysisContext):
            return context
        try:
            return RunAnalysisContext.model_validate(context)
        except ValidationError as exc:
            raise RagError(ErrorCode.CONTEXT_INVALID, "run_context is invalid") from exc

    @staticmethod
    def _config_check(name: str, configured: bool, detail: str) -> DiagnosticCheck:
        return DiagnosticCheck(
            name=name,
            status="available" if configured else "unconfigured",
            detail=detail,
            error_code=None if configured else ErrorCode.CONFIG_MISSING.value,
        )

    @staticmethod
    def _load_evaluation_cases(path: Path) -> list[EvaluationCase]:
        text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
            raw_cases = payload.get("cases", []) if isinstance(payload, dict) else payload
        except json.JSONDecodeError:
            raw_cases = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(raw_cases, list):
            raise RagError(
                ErrorCode.SOURCE_UNSUPPORTED,
                "evaluation cases must be a JSON list or JSONL",
            )
        try:
            return [EvaluationCase.model_validate(item) for item in raw_cases]
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0] if exc.errors() else {}
            location = ".".join(str(part) for part in first.get("loc", ())) or "unknown"
            detail = str(first.get("msg", "validation failed"))
            raise RagError(
                ErrorCode.SOURCE_UNSUPPORTED,
                f"evaluation case schema is invalid at {location}: {detail}",
            ) from exc

    @staticmethod
    def _aggregate_metrics(
        results: Sequence[EvaluationCaseResult],
    ) -> dict[str, float | None]:
        if not results:
            return {
                "ranking_case_count": 0.0,
                "recall_at_k": None,
                "mrr": None,
                "ndcg_at_k": None,
                "citation_completeness": None,
                "mean_latency_ms": None,
                "p95_latency_ms": None,
            }

        latencies = sorted(item.latency_ms for item in results)
        position = (len(latencies) - 1) * 0.95
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            p95_latency = latencies[lower]
        else:
            weight = position - lower
            p95_latency = latencies[lower] * (1.0 - weight) + latencies[upper] * weight

        def metric(name: str) -> tuple[float | None, float]:
            values = [
                float(value)
                for item in results
                if (value := getattr(item, name)) is not None
            ]
            return (sum(values) / len(values) if values else None, float(len(values)))

        recall, ranking_count = metric("recall_at_k")
        mrr, _ = metric("reciprocal_rank")
        ndcg, _ = metric("ndcg_at_k")
        route, route_count = metric("route_accuracy")
        entity, entity_count = metric("entity_coverage")
        required_fields, required_fields_count = metric("required_fields_accuracy")
        source_language, source_language_count = metric("source_language_accuracy")
        status, status_count = metric("status_accuracy")
        warning, warning_count = metric("warning_accuracy")
        must_avoid, must_avoid_count = metric("must_avoid_accuracy")
        condition, condition_count = metric("condition_match_accuracy")
        return {
            "ranking_case_count": ranking_count,
            "recall_at_k": recall,
            "mrr": mrr,
            "ndcg_at_k": ndcg,
            "citation_completeness": sum(item.citation_completeness for item in results)
            / len(results),
            "route_case_count": route_count,
            "route_accuracy": route,
            "entity_case_count": entity_count,
            "entity_coverage": entity,
            "required_fields_case_count": required_fields_count,
            "required_fields_accuracy": required_fields,
            "source_language_case_count": source_language_count,
            "source_language_accuracy": source_language,
            "status_case_count": status_count,
            "status_accuracy": status,
            "warning_case_count": warning_count,
            "warning_accuracy": warning,
            "must_avoid_case_count": must_avoid_count,
            "must_avoid_accuracy": must_avoid,
            "condition_match_case_count": condition_count,
            "condition_match_accuracy": condition,
            "mean_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": p95_latency,
        }
