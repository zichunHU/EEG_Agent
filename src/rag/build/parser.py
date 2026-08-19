"""Source validation, MinerU/Markdown parsing, cleaning, and section-aware chunking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import re
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from collections.abc import AsyncIterator
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from rag.config import RagSettings
from rag.models import (
    ErrorCode,
    ImportMode,
    ParsedBlock,
    ParsedDocument,
    Passage,
    PassageType,
    RagError,
)

PARSER_VERSION = "1.3"
_PDF_MAGIC = b"%PDF-"
_TAIL_HEADING_RE = re.compile(
    r"^(acknowledg(?:e)?ments?|references|bibliography|funding|author contributions?|"
    r"conflicts? of interest|data availability|supplementary materials?)\s*$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")
_FIGURE_RE = re.compile(r"^(figure|fig\.)\s*\d+", re.IGNORECASE)
_TABLE_RE = re.compile(r"^table\s*\d+", re.IGNORECASE)
_METHOD_RE = re.compile(
    r"^(methods?|materials? and methods?|procedure|preprocessing)$",
    re.IGNORECASE,
)
_TOOL_RE = re.compile(r"\b(pop_[A-Za-z0-9_]+|eeg_[A-Za-z0-9_]+|EEGLAB|ERPLAB)\b")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pdf_bytes(
    data: bytes,
    *,
    error_code: ErrorCode = ErrorCode.SOURCE_UNSUPPORTED,
) -> None:
    """Reject empty, disguised, or structurally incomplete PDF payloads."""

    if not data.startswith(_PDF_MAGIC):
        raise RagError(error_code, "file extension is PDF but content is not")
    if b"%%EOF" not in data[-8192:]:
        raise RagError(error_code, "PDF is incomplete or missing its EOF marker")


def normalize_text(text: str) -> str:
    """Normalize whitespace while retaining paragraph and section boundaries."""

    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n[ ]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_local_source(path: Path, settings: RagSettings) -> tuple[ImportMode, bytes, str]:
    """Validate a local PDF/Markdown path without following unsafe or unsupported inputs."""

    try:
        resolved = path.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise RagError(ErrorCode.SOURCE_NOT_FOUND, f"source not found: {path}") from exc
    if not resolved.is_file() or resolved.is_symlink():
        raise RagError(ErrorCode.SOURCE_UNSUPPORTED, f"source must be a regular file: {path}")
    size = resolved.stat().st_size
    if size <= 0 or size > settings.max_source_bytes:
        raise RagError(
            ErrorCode.SOURCE_UNSUPPORTED,
            f"source size is outside the allowed range: {path.name}",
        )
    suffix = resolved.suffix.lower()
    if suffix not in {".pdf", ".md", ".markdown"}:
        raise RagError(ErrorCode.SOURCE_UNSUPPORTED, f"unsupported source type: {suffix}")
    data = resolved.read_bytes()
    if suffix == ".pdf":
        validate_pdf_bytes(data)
        guessed, _ = mimetypes.guess_type(resolved.name)
        if guessed not in {None, "application/pdf"}:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "invalid PDF MIME type")
        mode = ImportMode.LOCAL_PDF
    else:
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "Markdown must be UTF-8 encoded") from exc
        if not decoded.strip():
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "Markdown source is empty")
        mode = ImportMode.MARKDOWN
    return mode, data, sha256_bytes(data)


def store_managed_source(
    data: bytes,
    *,
    content_hash: str,
    suffix: str,
    settings: RagSettings,
) -> Path:
    """Store one immutable content-addressed source without overwriting user input."""

    destination = settings.resolved_raw_dir / content_hash[:2] / f"{content_hash}{suffix.lower()}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(destination) != content_hash:
            raise RagError(ErrorCode.SOURCE_UNSUPPORTED, "managed source hash collision detected")
        return destination
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{content_hash}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return destination


class MinerUClient:
    """Resilient adapter for MinerU precision v4 and legacy multipart APIs."""

    _TRANSIENT_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
    _TRANSIENT_API_CODES = {"-10001", "-60001", "-60007", "-60008"}
    _AUTH_API_CODES = {"A0202", "A0211"}
    _RUNNING_STATES = {
        "waiting-file",
        "uploading",
        "pending",
        "running",
        "converting",
    }

    def __init__(
        self,
        settings: RagSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    async def parse_pdf(self, path: Path) -> ParsedDocument:
        if not self.settings.mineru_endpoint:
            raise RagError(ErrorCode.CONFIG_MISSING, "MinerU endpoint is not configured")
        if self.settings.mineru_api_mode == "legacy_multipart":
            return await self._parse_legacy_multipart(path)
        if not self.settings.mineru_token:
            raise RagError(
                ErrorCode.CONFIG_MISSING,
                "MinerU precision_v4 requires EEG_AGENT_RAG_MINERU_TOKEN",
            )
        return await self._parse_precision_v4(path)

    async def _parse_precision_v4(self, path: Path) -> ParsedDocument:
        base_url = self._precision_base_url(self.settings.mineru_endpoint or "")
        upload_request_url = f"{base_url}/api/v4/file-urls/batch"
        result_query_prefix = f"{base_url}/api/v4/extract-results/batch"
        token = self.settings.mineru_token
        if token is None:  # guarded by parse_pdf; keeps type checking explicit
            raise RagError(ErrorCode.CONFIG_MISSING, "MinerU token is not configured")
        auth_headers = {
            "Authorization": f"Bearer {token.get_secret_value()}",
            "Accept": "application/json",
        }
        content_hash = await asyncio.to_thread(sha256_file, path)
        data_id = f"eeg_{content_hash[:48]}"
        file_spec: dict[str, Any] = {
            "name": path.name,
            "data_id": data_id,
            "is_ocr": self.settings.mineru_is_ocr,
        }
        request_payload: dict[str, Any] = {
            "files": [file_spec],
            "model_version": self.settings.mineru_model_version,
            "language": self.settings.mineru_language,
            "enable_table": self.settings.mineru_enable_table,
            "enable_formula": self.settings.mineru_enable_formula,
        }
        timeout = httpx.Timeout(self.settings.mineru_timeout_seconds)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            submitted = await self._request_json(
                client,
                "POST",
                upload_request_url,
                stage="request upload URL",
                headers=auth_headers,
                json_body=request_payload,
            )
            submit_data = self._require_api_success(submitted, stage="request upload URL")
            batch_id = str(submit_data.get("batch_id") or "").strip()
            upload_urls = submit_data.get("file_urls")
            if not batch_id or not isinstance(upload_urls, list) or not upload_urls:
                raise RagError(
                    ErrorCode.PARSE_FAILED,
                    self._api_context_message(
                        "MinerU upload-URL response is incomplete",
                        submitted,
                    ),
                )
            upload_url = str(upload_urls[0] or "").strip()
            if not upload_url:
                raise RagError(
                    ErrorCode.PARSE_FAILED,
                    f"MinerU returned an empty upload URL; batch_id={batch_id}",
                )
            await self._upload_signed_file(client, upload_url, path, batch_id=batch_id)
            result, trace_id = await self._poll_precision_result(
                client,
                f"{result_query_prefix}/{batch_id}",
                auth_headers,
                batch_id=batch_id,
                data_id=data_id,
                filename=path.name,
            )
            zip_url = str(result.get("full_zip_url") or "").strip()
            if not zip_url:
                raise RagError(
                    ErrorCode.PARSE_FAILED,
                    f"MinerU task completed without full_zip_url; batch_id={batch_id}",
                )
            zip_path = await self._download_result_zip(
                client,
                zip_url,
                batch_id=batch_id,
            )
        try:
            markdown = await asyncio.to_thread(self._read_full_markdown, zip_path)
        finally:
            zip_path.unlink(missing_ok=True)
        parsed = parse_markdown_text(
            markdown,
            fallback_title=path.stem,
            parser_name="mineru",
        )
        return parsed.model_copy(
            update={
                "metadata": {
                    **parsed.metadata,
                    "mineru_api_mode": "precision_v4",
                    "mineru_batch_id": batch_id,
                    "mineru_trace_id": trace_id,
                    "mineru_model_version": self.settings.mineru_model_version,
                    "mineru_data_id": data_id,
                    "mineru_result_file": str(result.get("file_name") or path.name),
                    "mineru_full_zip_url": zip_url,
                }
            }
        )

    async def _parse_legacy_multipart(self, path: Path) -> ParsedDocument:
        headers: dict[str, str] = {}
        if self.settings.mineru_token:
            headers["Authorization"] = (
                f"Bearer {self.settings.mineru_token.get_secret_value()}"
            )
        last_error: Exception | None = None
        for attempt in range(1, self.settings.mineru_retries + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.settings.mineru_timeout_seconds,
                    follow_redirects=True,
                    transport=self._transport,
                ) as client:
                    with path.open("rb") as handle:
                        response = await client.post(
                            self.settings.mineru_endpoint or "",
                            headers=headers,
                            files={"file": (path.name, handle, "application/pdf")},
                            data={"output_format": "markdown", "include_pages": "true"},
                        )
                if response.status_code in {401, 403}:
                    raise RagError(ErrorCode.CONFIG_MISSING, "MinerU authentication failed")
                response.raise_for_status()
                payload = response.json()
                parsed = self._parse_response(payload, fallback_title=path.stem)
                return parsed.model_copy(
                    update={
                        "metadata": {
                            **parsed.metadata,
                            "mineru_api_mode": "legacy_multipart",
                        }
                    }
                )
            except RagError:
                raise
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                last_error = exc
                if attempt < self.settings.mineru_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
        detail = self._exception_detail(last_error)
        raise RagError(
            ErrorCode.PARSE_FAILED,
            f"MinerU legacy multipart parsing failed: {detail}",
            retryable=True,
        ) from last_error

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        stage: str,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, self.settings.mineru_retries + 1):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                )
                if response.status_code in {401, 403}:
                    raise RagError(
                        ErrorCode.CONFIG_MISSING,
                        f"MinerU authentication failed while attempting to {stage}",
                    )
                if response.status_code >= 400:
                    retryable = response.status_code in self._TRANSIENT_HTTP_STATUS
                    message = (
                        f"MinerU failed to {stage}: HTTP {response.status_code}; "
                        f"response={self._response_excerpt(response)}"
                    )
                    if retryable and attempt < self.settings.mineru_retries:
                        await asyncio.sleep(min(2 ** (attempt - 1), 4))
                        continue
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        message,
                        retryable=retryable,
                    )
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("response JSON is not an object")
                api_code = str(payload.get("code", ""))
                if api_code in self._AUTH_API_CODES:
                    raise RagError(
                        ErrorCode.CONFIG_MISSING,
                        self._api_context_message(
                            f"MinerU authentication failed while attempting to {stage}",
                            payload,
                        ),
                    )
                if (
                    api_code in self._TRANSIENT_API_CODES
                    and attempt < self.settings.mineru_retries
                ):
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
                    continue
                return payload
            except RagError:
                raise
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                last_error = exc
                if attempt < self.settings.mineru_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
        detail = self._exception_detail(last_error)
        raise RagError(
            ErrorCode.PARSE_FAILED,
            f"MinerU failed to {stage}: {detail}",
            retryable=True,
        ) from last_error

    def _require_api_success(
        self,
        payload: dict[str, Any],
        *,
        stage: str,
    ) -> dict[str, Any]:
        code = str(payload.get("code", ""))
        if code not in {"0", "0.0"}:
            error_code = (
                ErrorCode.CONFIG_MISSING
                if code in self._AUTH_API_CODES
                else ErrorCode.PARSE_FAILED
            )
            raise RagError(
                error_code,
                self._api_context_message(f"MinerU failed to {stage}", payload),
                retryable=code in self._TRANSIENT_API_CODES,
            )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise RagError(
                ErrorCode.PARSE_FAILED,
                self._api_context_message(
                    f"MinerU returned invalid data while attempting to {stage}",
                    payload,
                ),
            )
        return data

    async def _upload_signed_file(
        self,
        client: httpx.AsyncClient,
        upload_url: str,
        path: Path,
        *,
        batch_id: str,
    ) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.settings.mineru_retries + 1):
            try:
                response = await client.put(
                    upload_url,
                    content=self._file_chunks(path),
                    headers={"Content-Length": str(path.stat().st_size)},
                )
                if 200 <= response.status_code < 300:
                    return
                retryable = response.status_code in self._TRANSIENT_HTTP_STATUS
                message = (
                    f"MinerU signed upload failed: HTTP {response.status_code}; "
                    f"batch_id={batch_id}; response={self._response_excerpt(response)}"
                )
                if retryable and attempt < self.settings.mineru_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
                    continue
                raise RagError(
                    ErrorCode.PARSE_FAILED,
                    message,
                    retryable=retryable,
                )
            except RagError:
                raise
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < self.settings.mineru_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
        detail = self._exception_detail(last_error)
        raise RagError(
            ErrorCode.PARSE_FAILED,
            f"MinerU signed upload failed: {detail}; batch_id={batch_id}",
            retryable=True,
        ) from last_error

    async def _poll_precision_result(
        self,
        client: httpx.AsyncClient,
        result_url: str,
        headers: dict[str, str],
        *,
        batch_id: str,
        data_id: str,
        filename: str,
    ) -> tuple[dict[str, Any], str]:
        deadline = time.monotonic() + self.settings.mineru_poll_timeout_seconds
        last_state = "submitted"
        last_trace_id = ""
        while True:
            payload = await self._request_json(
                client,
                "GET",
                result_url,
                stage="query parse result",
                headers=headers,
            )
            data = self._require_api_success(payload, stage="query parse result")
            last_trace_id = str(payload.get("trace_id") or last_trace_id)
            result = self._select_extract_result(data, data_id=data_id, filename=filename)
            if result is not None:
                state = str(result.get("state") or "").strip().lower()
                last_state = state or last_state
                if state == "done":
                    return result, last_trace_id
                if state == "failed":
                    err_code = str(result.get("err_code") or "")
                    err_msg = str(result.get("err_msg") or "unknown parse failure")
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        (
                            "MinerU parse task failed: "
                            f"err_code={err_code or 'unknown'}; err_msg={err_msg}; "
                            f"batch_id={batch_id}; trace_id={last_trace_id or 'unknown'}"
                        ),
                        retryable=err_code in self._TRANSIENT_API_CODES,
                    )
                if state and state not in self._RUNNING_STATES:
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        (
                            f"MinerU returned unknown task state={state}; "
                            f"batch_id={batch_id}; trace_id={last_trace_id or 'unknown'}"
                        ),
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RagError(
                    ErrorCode.PARSE_FAILED,
                    (
                        "MinerU parse polling timed out: "
                        f"last_state={last_state}; batch_id={batch_id}; "
                        f"timeout={self.settings.mineru_poll_timeout_seconds}s"
                    ),
                    retryable=True,
                )
            await asyncio.sleep(min(self.settings.mineru_poll_interval_seconds, remaining))

    @staticmethod
    def _select_extract_result(
        data: dict[str, Any],
        *,
        data_id: str,
        filename: str,
    ) -> dict[str, Any] | None:
        raw_results = data.get("extract_result")
        if isinstance(raw_results, dict):
            results = [raw_results]
        elif isinstance(raw_results, list):
            results = [item for item in raw_results if isinstance(item, dict)]
        else:
            return None
        for result in results:
            if str(result.get("data_id") or "") == data_id:
                return result
        for result in results:
            if str(result.get("file_name") or "") == filename:
                return result
        return results[0] if len(results) == 1 else None

    async def _download_result_zip(
        self,
        client: httpx.AsyncClient,
        zip_url: str,
        *,
        batch_id: str,
    ) -> Path:
        self.settings.resolved_temp_dir.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        for attempt in range(1, self.settings.mineru_retries + 1):
            descriptor, temp_name = tempfile.mkstemp(
                prefix=f"mineru-{batch_id[:12]}-",
                suffix=".zip",
                dir=self.settings.resolved_temp_dir,
            )
            os.close(descriptor)
            temp_path = Path(temp_name)
            try:
                async with client.stream(
                    "GET",
                    zip_url,
                    headers={"Accept": "application/zip, application/octet-stream"},
                ) as response:
                    if response.status_code >= 400:
                        retryable = response.status_code in self._TRANSIENT_HTTP_STATUS
                        if retryable and attempt < self.settings.mineru_retries:
                            await response.aread()
                            temp_path.unlink(missing_ok=True)
                            await asyncio.sleep(min(2 ** (attempt - 1), 4))
                            continue
                        body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                        raise RagError(
                            ErrorCode.PARSE_FAILED,
                            (
                                "MinerU result download failed: "
                                f"HTTP {response.status_code}; batch_id={batch_id}; "
                                f"response={body}"
                            ),
                            retryable=retryable,
                        )
                    total = 0
                    with temp_path.open("wb") as output:
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            if total > self.settings.mineru_max_result_bytes:
                                raise RagError(
                                    ErrorCode.PARSE_FAILED,
                                    (
                                        "MinerU result ZIP exceeds configured size limit: "
                                        f"limit={self.settings.mineru_max_result_bytes}; "
                                        f"batch_id={batch_id}"
                                    ),
                                )
                            output.write(chunk)
                if temp_path.stat().st_size == 0:
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        f"MinerU returned an empty result ZIP; batch_id={batch_id}",
                    )
                return temp_path
            except RagError:
                temp_path.unlink(missing_ok=True)
                raise
            except (httpx.HTTPError, OSError) as exc:
                temp_path.unlink(missing_ok=True)
                last_error = exc
                if attempt < self.settings.mineru_retries:
                    await asyncio.sleep(min(2 ** (attempt - 1), 4))
        detail = self._exception_detail(last_error)
        raise RagError(
            ErrorCode.PARSE_FAILED,
            f"MinerU result download failed: {detail}; batch_id={batch_id}",
            retryable=True,
        ) from last_error

    def _read_full_markdown(self, zip_path: Path) -> str:
        try:
            with zipfile.ZipFile(zip_path) as archive:
                candidates = [
                    info
                    for info in archive.infolist()
                    if not info.is_dir()
                    and PurePosixPath(info.filename).name.casefold() == "full.md"
                ]
                if not candidates:
                    candidates = [
                        info
                        for info in archive.infolist()
                        if not info.is_dir()
                        and PurePosixPath(info.filename).name.casefold().endswith("_full.md")
                    ]
                if not candidates:
                    names = ", ".join(
                        info.filename for info in archive.infolist()[:10]
                    )
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        f"MinerU result ZIP contains no full.md; entries={names}",
                    )
                selected = min(candidates, key=lambda item: (len(item.filename), item.filename))
                if selected.file_size <= 0:
                    raise RagError(ErrorCode.PARSE_FAILED, "MinerU full.md is empty")
                if selected.file_size > self.settings.mineru_max_result_bytes:
                    raise RagError(
                        ErrorCode.PARSE_FAILED,
                        "MinerU full.md exceeds configured result size limit",
                    )
                raw = archive.read(selected)
        except RagError:
            raise
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            raise RagError(
                ErrorCode.PARSE_FAILED,
                f"MinerU returned an invalid result ZIP: {self._exception_detail(exc)}",
            ) from exc
        try:
            markdown = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise RagError(
                ErrorCode.PARSE_FAILED,
                "MinerU full.md is not valid UTF-8",
            ) from exc
        if not markdown.strip():
            raise RagError(ErrorCode.PARSE_FAILED, "MinerU full.md contains no text")
        return markdown

    async def _file_chunks(self, path: Path) -> AsyncIterator[bytes]:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                yield chunk
                await asyncio.sleep(0)

    @staticmethod
    def _precision_base_url(endpoint: str) -> str:
        parsed = urlsplit(endpoint.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise RagError(
                ErrorCode.CONFIG_MISSING,
                "MinerU endpoint must be an absolute HTTP(S) URL",
            )
        path = parsed.path.rstrip("/")
        known_suffixes = (
            "/api/v4/file-urls/batch",
            "/api/v4/extract-results/batch",
            "/api/v4/extract/task",
            "/api/v4",
        )
        for suffix in known_suffixes:
            if path.endswith(suffix):
                path = path[: -len(suffix)]
                break
        return urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/"), "", ""))

    @classmethod
    def _api_context_message(cls, prefix: str, payload: dict[str, Any]) -> str:
        code = payload.get("code", "unknown")
        msg = payload.get("msg", "unknown")
        trace_id = payload.get("trace_id", "unknown")
        return f"{prefix}: code={code}; msg={msg}; trace_id={trace_id}"

    @staticmethod
    def _response_excerpt(response: httpx.Response) -> str:
        content_type = response.headers.get("content-type", "")
        text = response.text.replace("\r", " ").replace("\n", " ").strip()
        return f"content_type={content_type}; body={text[:300]}"

    @staticmethod
    def _exception_detail(error: Exception | None) -> str:
        if error is None:
            return "unknown error"
        text = str(error).strip()
        return f"{type(error).__name__}: {text or 'no detail'}"

    def _parse_response(self, payload: Any, *, fallback_title: str) -> ParsedDocument:
        """Parse the legacy synchronous response shape."""

        if not isinstance(payload, dict):
            raise RagError(ErrorCode.PARSE_FAILED, "MinerU returned an invalid response")
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            raise RagError(ErrorCode.PARSE_FAILED, "MinerU response data is invalid")
        pages = data.get("pages")
        if isinstance(pages, list) and any(isinstance(page, dict) for page in pages):
            page_document = self._parse_pages(pages, fallback_title=fallback_title)
            if page_document is not None:
                return page_document.model_copy(
                    update={
                        "metadata": {
                            **page_document.metadata,
                            "mineru_request_id": str(
                                payload.get("request_id")
                                or data.get("request_id")
                                or ""
                            ),
                        }
                    }
                )
        markdown = (
            data.get("markdown")
            or data.get("full_md")
            or data.get("content")
            or data.get("text")
        )
        if not isinstance(markdown, str) or not markdown.strip():
            raise RagError(ErrorCode.PARSE_FAILED, "MinerU response contains no parseable text")
        parsed = parse_markdown_text(
            markdown,
            fallback_title=fallback_title,
            parser_name="mineru",
        )
        return parsed.model_copy(
            update={
                "metadata": {
                    **parsed.metadata,
                    "mineru_request_id": str(
                        payload.get("request_id")
                        or data.get("request_id")
                        or ""
                    ),
                }
            }
        )

    @staticmethod
    def _parse_pages(
        pages: list[Any],
        *,
        fallback_title: str,
    ) -> ParsedDocument | None:
        normalized_parts: list[str] = []
        blocks: list[ParsedBlock] = []
        title = fallback_title
        cursor = 0
        parsed_page_count = 0
        for index, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                continue
            page_text = page.get("markdown") or page.get("text") or page.get("content")
            if not isinstance(page_text, str) or not page_text.strip():
                continue
            page_number_raw = page.get("page_number") or page.get("page_no") or index
            try:
                page_number = max(1, int(page_number_raw))
            except (TypeError, ValueError):
                page_number = index
            parsed_page = parse_markdown_text(
                page_text,
                fallback_title=fallback_title,
                parser_name="mineru",
            )
            if parsed_page_count == 0:
                title = parsed_page.title
            if normalized_parts:
                normalized_parts.append("\n\n")
                cursor += 2
            page_offset = cursor
            normalized_parts.append(parsed_page.normalized_text)
            cursor += len(parsed_page.normalized_text)
            for block in parsed_page.blocks:
                blocks.append(
                    block.model_copy(
                        update={
                            "page_start": page_number,
                            "page_end": page_number,
                            "char_start": page_offset + block.char_start,
                            "char_end": page_offset + block.char_end,
                        }
                    )
                )
            parsed_page_count += 1
        if not blocks:
            return None
        return ParsedDocument(
            title=title,
            normalized_text="".join(normalized_parts),
            blocks=blocks,
            parser_name="mineru",
            parser_version=PARSER_VERSION,
            metadata={
                "block_count": len(blocks),
                "page_count": parsed_page_count,
            },
        )

def _strip_repeated_page_noise(lines: list[str]) -> list[str]:
    stripped = [line.strip() for line in lines]
    candidates = Counter(
        line
        for line in stripped
        if line and len(line) <= 100 and not _HEADING_RE.match(line) and not line.isdigit()
    )
    repeated = {line for line, count in candidates.items() if count >= 3}
    cleaned: list[str] = []
    for line in lines:
        normalized = line.strip()
        if normalized.isdigit():
            continue
        if normalized in repeated:
            continue
        if re.fullmatch(r"\d+\s*/\s*\d+", normalized):
            continue
        if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", normalized, re.I):
            if len(normalized) < 160:
                continue
        cleaned.append(line)
    return cleaned


def _truncate_tail_sections(lines: list[str]) -> list[str]:
    """Cut only at a standalone tail-module heading, never on incidental body words."""

    for index, line in enumerate(lines):
        heading = _HEADING_RE.match(line.strip())
        candidate = heading.group(2).strip() if heading else line.strip()
        if _TAIL_HEADING_RE.fullmatch(candidate):
            return lines[:index]
    return lines


def _classify_block(section_title: str | None, text: str, *, in_code: bool = False) -> PassageType:
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    if _TABLE_RE.match(first_line) or ("|" in text and re.search(r"\|\s*:?-{3,}", text)):
        return PassageType.TABLE
    if _FIGURE_RE.match(first_line):
        return PassageType.FIGURE_CAPTION
    if section_title and _METHOD_RE.match(section_title):
        return PassageType.METHOD_NOTE
    if in_code or _TOOL_RE.search(text):
        return PassageType.TOOL_REFERENCE
    return PassageType.BODY


def parse_markdown_text(
    text: str,
    *,
    fallback_title: str,
    parser_name: str = "markdown",
) -> ParsedDocument:
    """Parse Markdown into cleaned, location-preserving semantic blocks."""

    original_lines = normalize_text(text).splitlines()
    lines = _truncate_tail_sections(_strip_repeated_page_noise(original_lines))
    section_stack: list[str] = []
    raw_blocks: list[tuple[list[str], str | None, str, bool]] = []
    buffer: list[str] = []
    in_code = False
    buffer_code = False
    title = fallback_title

    def flush() -> None:
        nonlocal buffer, buffer_code
        block_text = normalize_text("\n".join(buffer))
        if block_text:
            raw_blocks.append(
                (
                    section_stack.copy(),
                    section_stack[-1] if section_stack else None,
                    block_text,
                    buffer_code,
                )
            )
        buffer = []
        buffer_code = in_code

    for line in lines:
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match and not in_code:
            flush()
            level = len(heading_match.group(1))
            heading_text = normalize_text(heading_match.group(2))
            if level == 1 and title == fallback_title:
                title = heading_text
            section_stack = section_stack[: level - 1]
            section_stack.append(heading_text)
            continue
        if line.strip().startswith("```"):
            buffer_code = True
            in_code = not in_code
            buffer.append(line)
            if not in_code:
                flush()
            continue
        if not line.strip() and buffer and not in_code:
            flush()
            continue
        buffer.append(line)
    flush()

    normalized_parts: list[str] = []
    blocks: list[ParsedBlock] = []
    cursor = 0
    for section_path, section_title, block_text, was_code in raw_blocks:
        if len(block_text.strip()) < 2:
            continue
        if normalized_parts:
            normalized_parts.append("\n\n")
            cursor += 2
        start = cursor
        normalized_parts.append(block_text)
        cursor += len(block_text)
        blocks.append(
            ParsedBlock(
                section_path=section_path,
                section_title=section_title,
                passage_type=_classify_block(section_title, block_text, in_code=was_code),
                text=block_text,
                char_start=start,
                char_end=cursor,
            )
        )
    normalized = "".join(normalized_parts)
    if not blocks or not normalized.strip():
        raise RagError(ErrorCode.PARSE_FAILED, "parsed document is empty")
    return ParsedDocument(
        title=title,
        normalized_text=normalized,
        blocks=blocks,
        parser_name=parser_name,
        parser_version=PARSER_VERSION,
        metadata={"block_count": len(blocks)},
    )


def parse_markdown_file(path: Path) -> ParsedDocument:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise RagError(ErrorCode.PARSE_FAILED, f"unable to read Markdown: {path.name}") from exc
    return parse_markdown_text(text, fallback_title=path.stem)


@dataclass(slots=True)
class _PassageUnit:
    """One block or a losslessly merged run of adjacent BODY blocks."""

    section_path: list[str]
    section_title: str | None
    passage_type: PassageType
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    metadata: dict[str, Any]
    source_block_indices: list[int]


def _page_ranges_are_adjacent(left: _PassageUnit, right: _PassageUnit) -> bool:
    """Return whether two blocks may belong to one continuous page range."""

    if left.page_end is None or right.page_start is None:
        return True
    return right.page_start <= left.page_end + 1


def _can_merge_body_units(
    current: _PassageUnit,
    incoming: _PassageUnit,
    *,
    max_chars: int,
) -> bool:
    """Allow only semantically safe, bounded merges of adjacent body blocks."""

    if current.passage_type != PassageType.BODY:
        return False
    if incoming.passage_type != PassageType.BODY:
        return False
    if current.section_path != incoming.section_path:
        return False
    if current.section_title != incoming.section_title:
        return False
    if not _page_ranges_are_adjacent(current, incoming):
        return False

    # char_start/char_end refer to ParsedDocument.normalized_text. The span
    # therefore includes the exact blank-line separator between both blocks.
    return incoming.char_end - current.char_start <= max_chars


def _passage_units(
    parsed: ParsedDocument,
    *,
    merge_enabled: bool,
    merge_max_chars: int,
) -> list[_PassageUnit]:
    """
    Build passage inputs, greedily merging adjacent BODY blocks in one section.

    Tables, figure captions, method notes, tool references, section boundaries,
    and non-contiguous page ranges remain independent. Text is always sliced
    from ParsedDocument.normalized_text so evidence offsets stay auditable.
    """

    units: list[_PassageUnit] = []
    pending: _PassageUnit | None = None

    def flush_pending() -> None:
        nonlocal pending
        if pending is not None:
            units.append(pending)
            pending = None

    for block_index, block in enumerate(parsed.blocks):
        block_metadata = dict(block.metadata or {})
        incoming = _PassageUnit(
            section_path=list(block.section_path),
            section_title=block.section_title,
            passage_type=block.passage_type,
            text=block.text,
            char_start=block.char_start,
            char_end=block.char_end,
            page_start=block.page_start,
            page_end=block.page_end,
            metadata=block_metadata,
            source_block_indices=[block_index],
        )

        if not merge_enabled or incoming.passage_type != PassageType.BODY:
            flush_pending()
            units.append(incoming)
            continue

        if pending is None:
            pending = incoming
            continue

        if not _can_merge_body_units(
            pending,
            incoming,
            max_chars=merge_max_chars,
        ):
            flush_pending()
            pending = incoming
            continue

        merged_text = parsed.normalized_text[
            pending.char_start : incoming.char_end
        ]
        if not merged_text:
            # Defensive fallback: this should never occur for validated blocks.
            merged_text = f"{pending.text}\n\n{incoming.text}"

        pending.text = merged_text
        pending.char_end = incoming.char_end
        pending.page_start = (
            incoming.page_start
            if pending.page_start is None
            else pending.page_start
            if incoming.page_start is None
            else min(pending.page_start, incoming.page_start)
        )
        pending.page_end = (
            incoming.page_end
            if pending.page_end is None
            else pending.page_end
            if incoming.page_end is None
            else max(pending.page_end, incoming.page_end)
        )
        pending.source_block_indices.extend(incoming.source_block_indices)

    flush_pending()

    for unit in units:
        unit.metadata = {
            **unit.metadata,
            "merged_body_blocks": len(unit.source_block_indices) > 1,
            "merged_block_count": len(unit.source_block_indices),
            "source_block_indices": unit.source_block_indices,
        }

    return units


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    target: int,
) -> list[tuple[int, int]]:
    """
    Hard-split one sentence-like span that exceeds target.

    Prefer whitespace near the target boundary. This is a safety fallback for
    OCR output, formulas, captions, or malformed text without sentence breaks.
    """

    spans: list[tuple[int, int]] = []
    cursor = start

    while end - cursor > target:
        preferred = cursor + target
        lower_bound = cursor + max(1, target // 2)

        split_at = -1
        for candidate in range(preferred, lower_bound - 1, -1):
            if text[candidate - 1].isspace():
                split_at = candidate
                break

        if split_at <= cursor:
            split_at = preferred

        piece_end = split_at
        while piece_end > cursor and text[piece_end - 1].isspace():
            piece_end -= 1
        if piece_end <= cursor:
            piece_end = split_at

        spans.append((cursor, piece_end))
        cursor = split_at
        while cursor < end and text[cursor].isspace():
            cursor += 1

    if cursor < end:
        spans.append((cursor, end))

    return spans


def _sentence_chunks(text: str, target: int, overlap: int) -> list[tuple[int, int, str]]:
    """Group complete sentence spans while retaining exact source offsets."""

    if len(text) <= target:
        return [(0, len(text), text)]

    boundaries = [0]
    for match in re.finditer(r"(?<=[.!?。！？])\s+|\n{2,}", text):
        boundaries.append(match.end())
    boundaries.append(len(text))

    units: list[tuple[int, int]] = []
    for unit_start, unit_end in zip(boundaries, boundaries[1:]):
        while unit_start < unit_end and text[unit_start].isspace():
            unit_start += 1
        while unit_end > unit_start and text[unit_end - 1].isspace():
            unit_end -= 1
        if unit_end <= unit_start:
            continue

        if unit_end - unit_start <= target:
            units.append((unit_start, unit_end))
        else:
            units.extend(
                _split_oversized_span(
                    text,
                    unit_start,
                    unit_end,
                    target,
                )
            )

    if not units:
        return [(0, len(text), text)]

    chunks: list[tuple[int, int, str]] = []
    index = 0

    while index < len(units):
        chunk_start = units[index][0]
        chunk_end = units[index][1]
        next_index = index + 1

        while next_index < len(units):
            proposed_end = units[next_index][1]
            if proposed_end - chunk_start > target:
                break
            chunk_end = proposed_end
            next_index += 1

        chunks.append(
            (
                chunk_start,
                chunk_end,
                text[chunk_start:chunk_end],
            )
        )

        if next_index >= len(units):
            break

        overlap_boundary = max(chunk_start + 1, chunk_end - overlap)
        resumed = next_index
        for candidate_index in range(index + 1, next_index):
            if units[candidate_index][0] >= overlap_boundary:
                resumed = candidate_index
                break

        index = max(index + 1, resumed)

    return chunks


def stable_passage_id(
    source_id: str,
    text: str,
    section_path: list[str],
    occurrence: int,
) -> str:
    """Generate a stable ID from source, normalized text, hierarchy, and occurrence."""

    text_hash = hashlib.sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()
    material = json.dumps(
        [source_id, text_hash, section_path, occurrence],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        "psg_"
        + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
    )


def split_passages(
    source_id: str,
    parsed: ParsedDocument,
    settings: RagSettings,
) -> list[Passage]:
    """
    Create section-aware passages with lossless adjacent BODY-block merging.

    Existing RagSettings remain sufficient. Optional future settings are also
    recognized through getattr without making this parser depend on a newer
    configuration schema:

    - passage_merge_small_blocks: defaults to True
    - passage_merge_max_chars: defaults to passage_target_chars
    """

    target_chars = int(settings.passage_target_chars)
    overlap_chars = int(settings.passage_overlap_chars)
    min_chars = int(settings.passage_min_chars)

    merge_enabled = bool(
        getattr(settings, "passage_merge_small_blocks", True)
    )
    configured_merge_max = int(
        getattr(settings, "passage_merge_max_chars", target_chars)
    )
    merge_max_chars = max(min_chars, configured_merge_max)

    units = _passage_units(
        parsed,
        merge_enabled=merge_enabled,
        merge_max_chars=merge_max_chars,
    )

    passages: list[Passage] = []
    seen_text: Counter[str] = Counter()

    for unit_index, unit in enumerate(units, start=1):
        chunks = _sentence_chunks(
            unit.text,
            target_chars,
            overlap_chars,
        )

        parent_id: str | None = None
        if len(chunks) > 1:
            parent_id = stable_passage_id(
                source_id,
                unit.text,
                unit.section_path,
                0,
            )

        for local_index, (
            local_start,
            local_end,
            chunk_text,
        ) in enumerate(chunks, start=1):
            normalized = normalize_text(chunk_text)
            if len(normalized) < min_chars:
                continue

            text_hash = hashlib.sha256(
                normalized.encode("utf-8")
            ).hexdigest()
            occurrence = seen_text[text_hash]
            seen_text[text_hash] += 1

            passage_id = stable_passage_id(
                source_id,
                normalized,
                unit.section_path,
                occurrence,
            )

            global_start = unit.char_start + local_start
            exact = parsed.normalized_text[
                global_start : unit.char_start + local_end
            ]

            if normalize_text(exact) != normalized:
                located = parsed.normalized_text.find(
                    normalized,
                    unit.char_start,
                    unit.char_end + 1,
                )
                if located >= 0:
                    global_start = located

            global_end = global_start + len(normalized)

            passages.append(
                Passage(
                    passage_id=passage_id,
                    source_id=source_id,
                    parent_passage_id=parent_id,
                    section_path=unit.section_path,
                    section_title=unit.section_title,
                    passage_type=unit.passage_type,
                    text=normalized,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    char_start=global_start,
                    char_end=global_end,
                    token_count=max(
                        1,
                        len(re.findall(r"\w+|[^\w\s]", normalized)),
                    ),
                    metadata={
                        **unit.metadata,
                        "passage_unit_index": unit_index,
                        "chunk_index": local_index,
                        "chunk_count": len(chunks),
                    },
                    content_hash=text_hash,
                )
            )

    deduplicated: dict[tuple[str, str], Passage] = {}
    for passage in passages:
        key = (
            passage.content_hash,
            "/".join(passage.section_path),
        )
        deduplicated.setdefault(key, passage)

    result = sorted(
        deduplicated.values(),
        key=lambda item: (item.char_start, item.passage_id),
    )
    if not result:
        raise RagError(
            ErrorCode.PASSAGE_INVALID,
            "no valid passages were produced",
        )
    return result


async def parse_managed_source(
    path: Path,
    mode: ImportMode,
    settings: RagSettings,
    *,
    mineru_client: MinerUClient | None = None,
) -> ParsedDocument:
    """Dispatch PDFs to MinerU and Markdown to the local parser, with no parallel PDF route."""

    if mode in {ImportMode.LOCAL_PDF, ImportMode.ZOTERO_PDF}:
        client = mineru_client or MinerUClient(settings)
        return await client.parse_pdf(path)
    if mode is ImportMode.MARKDOWN:
        return await asyncio.to_thread(parse_markdown_file, path)
    raise RagError(ErrorCode.SOURCE_UNSUPPORTED, f"unsupported import mode: {mode}")
