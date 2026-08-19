"""Atomic persistent cache and resumable operation checkpoints for RAG work."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from rag.config import RagSettings
from rag.models import ErrorCode, RagError, utc_now

_CHECKPOINT_SCHEMA_VERSION = "2"
_OPERATION_STORAGE_PREFIX_LIMIT = 72
_WINDOWS_RESERVED_BASENAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def stable_fingerprint(payload: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for JSON-compatible input."""

    material = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def operation_storage_key(operation_id: str) -> str:
    """Return a deterministic cross-platform directory name for an operation ID.

    Harness operation IDs intentionally contain ``:`` separators, for example
    ``run_x:step_y:rag_retrieve``.  ``:`` is legal in a POSIX filename but is
    illegal in a Windows filename, so using the logical operation ID directly as
    a directory name makes HTTP RAG retrieval fail immediately on Windows with
    ``OSError``/``WinError 123``.

    The logical ID remains unchanged in API responses and operation documents.
    Only the on-disk directory key is normalized.  A digest is appended whenever
    normalization is needed so IDs that differ only by punctuation cannot
    collide.  Already-safe generated IDs (``ragop_*``) retain their historical
    directory names for backward compatibility with existing checkpoints.
    """

    if not operation_id:
        raise ValueError("operation_id must not be empty")

    normalized = "".join(
        character
        if character.isascii()
        and (character.isalnum() or character in {"-", "_", "."})
        else "_"
        for character in operation_id
    ).rstrip(" .")
    if normalized in {"", ".", ".."}:
        normalized = "operation"

    basename = normalized.split(".", 1)[0].upper()
    is_windows_reserved = basename in _WINDOWS_RESERVED_BASENAMES
    is_already_portable = (
        normalized == operation_id
        and len(normalized) <= _OPERATION_STORAGE_PREFIX_LIMIT
        and not is_windows_reserved
    )
    if is_already_portable:
        return normalized

    digest = hashlib.sha256(operation_id.encode("utf-8")).hexdigest()[:12]
    prefix = normalized[:_OPERATION_STORAGE_PREFIX_LIMIT].rstrip(" ._-") or "operation"
    if prefix.split(".", 1)[0].upper() in _WINDOWS_RESERVED_BASENAMES:
        prefix = f"operation_{prefix}"
    return f"{prefix}--{digest}"


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON durably enough for process restart recovery."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class PersistentCache:
    """Content-addressed JSON cache with atomic writes and corruption isolation."""

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self.root = settings.resolved_cache_dir
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.settings.cache_enabled

    def key(self, namespace: str, payload: Any) -> str:
        return stable_fingerprint({"namespace": namespace, "payload": payload})

    def get(self, namespace: str, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = self._path(namespace, key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            corrupt = path.with_suffix(path.suffix + ".corrupt")
            try:
                os.replace(path, corrupt)
            except OSError:
                pass
            return None

    def set(self, namespace: str, key: str, payload: Any) -> None:
        if not self.enabled:
            return
        atomic_write_json(self._path(namespace, key), payload)

    def delete(self, namespace: str, key: str) -> None:
        try:
            self._path(namespace, key).unlink(missing_ok=True)
        except OSError:
            pass

    def _path(self, namespace: str, key: str) -> Path:
        safe_namespace = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in namespace
        )
        return self.root / safe_namespace / key[:2] / f"{key}.json"


class OperationCheckpoint:
    """Small atomic state document used to resume interrupted operations."""

    def __init__(self, process_dir: Path) -> None:
        self.process_dir = process_dir
        self.path = process_dir / "checkpoint.json"
        self.state: dict[str, Any] = {}

    def initialize(
        self,
        *,
        command: str,
        input_fingerprint: str,
        resume: bool,
        initial: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.path.is_file():
            existing = self._read()
            if not resume:
                raise RagError(
                    ErrorCode.CHECKPOINT_INVALID,
                    f"operation already exists: {self.process_dir.name}; use resume",
                )
            if existing.get("command") != command:
                raise RagError(ErrorCode.CHECKPOINT_INVALID, "checkpoint command does not match")
            if existing.get("input_fingerprint") != input_fingerprint:
                raise RagError(
                    ErrorCode.CHECKPOINT_INPUT_CHANGED,
                    "operation inputs changed; start a new operation instead of resuming",
                )
            if existing.get("status") == "succeeded":
                self.state = existing
                return dict(self.state)
            existing.setdefault("stages", {})
            existing["checkpoint_schema_version"] = _CHECKPOINT_SCHEMA_VERSION
            existing["resume_count"] = int(existing.get("resume_count", 0)) + 1
            existing["resumed_at"] = utc_now().isoformat()
            existing["status"] = "running"
            self.state = existing
            self._write()
            return dict(self.state)
        if resume:
            raise RagError(
                ErrorCode.CHECKPOINT_NOT_FOUND,
                f"checkpoint not found for operation: {self.process_dir.name}",
            )
        self.state = {
            "checkpoint_schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "command": command,
            "input_fingerprint": input_fingerprint,
            "status": "running",
            "stage": "started",
            "created_at": utc_now().isoformat(),
            "updated_at": utc_now().isoformat(),
            "resume_count": 0,
            "stages": {},
            **(initial or {}),
        }
        self._write()
        return dict(self.state)

    def update(self, **values: Any) -> dict[str, Any]:
        self.state.update(values)
        self.state["updated_at"] = utc_now().isoformat()
        self._write()
        return dict(self.state)

    def stage_status(self, stage: str) -> str | None:
        value = (self.state.get("stages") or {}).get(stage)
        return str(value.get("status")) if isinstance(value, dict) else None

    def stage_completed(self, stage: str) -> bool:
        return self.stage_status(stage) == "succeeded"

    def stage_begin(self, stage: str, **values: Any) -> None:
        stages = dict(self.state.get("stages") or {})
        previous = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
        stages[stage] = {
            **previous,
            "status": "running",
            "started_at": previous.get("started_at") or utc_now().isoformat(),
            "last_started_at": utc_now().isoformat(),
            "attempts": int(previous.get("attempts", 0)) + 1,
            **values,
        }
        self.update(stage=stage, stages=stages)

    def stage_succeed(self, stage: str, **values: Any) -> None:
        stages = dict(self.state.get("stages") or {})
        previous = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
        stages[stage] = {
            **previous,
            "status": "succeeded",
            "finished_at": utc_now().isoformat(),
            "error_code": None,
            "error_message": None,
            **values,
        }
        self.update(stage=stage, stages=stages)

    def stage_fail(self, stage: str, error: RagError, **values: Any) -> None:
        stages = dict(self.state.get("stages") or {})
        previous = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
        stages[stage] = {
            **previous,
            "status": "failed",
            "finished_at": utc_now().isoformat(),
            "error_code": error.code,
            "error_message": error.message,
            "retryable": error.retryable,
            **values,
        }
        self.update(stage=stage, stages=stages)

    def stage_skip(self, stage: str, reason: str, **values: Any) -> None:
        stages = dict(self.state.get("stages") or {})
        previous = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
        stages[stage] = {
            **previous,
            "status": "skipped",
            "finished_at": utc_now().isoformat(),
            "reason": reason,
            **values,
        }
        self.update(stage=stage, stages=stages)

    def stage_statuses(self) -> dict[str, str]:
        return {
            str(name): str(value.get("status", "unknown"))
            for name, value in (self.state.get("stages") or {}).items()
            if isinstance(value, dict)
        }

    def mark_failed(self, error: RagError, *, stage: str) -> None:
        self.update(
            status="failed",
            stage=stage,
            error_code=error.code,
            error_message=error.message,
            retryable=error.retryable,
        )

    def mark_succeeded(self, **values: Any) -> None:
        self.update(status="succeeded", stage="completed", retryable=False, **values)

    def _read(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise RagError(ErrorCode.CHECKPOINT_INVALID, "checkpoint is unreadable") from exc
        if not isinstance(payload, dict):
            raise RagError(ErrorCode.CHECKPOINT_INVALID, "checkpoint is not a JSON object")
        return payload

    def _write(self) -> None:
        atomic_write_json(self.path, self.state)


def latest_resumable_operation(
    settings: RagSettings,
    command: str,
    input_fingerprint: str | None = None,
) -> str | None:
    """Find the newest non-succeeded operation matching command and optional input."""

    candidates: list[tuple[float, str]] = []
    for process_dir in settings.resolved_operation_dir.iterdir():
        if not process_dir.is_dir():
            continue
        checkpoint_path = process_dir / "checkpoint.json"
        if not checkpoint_path.is_file():
            continue
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            continue
        if not isinstance(payload, dict) or payload.get("command") != command:
            continue
        if (
            input_fingerprint is not None
            and payload.get("input_fingerprint") != input_fingerprint
        ):
            continue
        if payload.get("status") == "succeeded":
            continue
        try:
            modified = checkpoint_path.stat().st_mtime
        except OSError:
            continue
        logical_operation_id: str | None = None
        operation_path = process_dir / "operation.json"
        if operation_path.is_file():
            try:
                operation_payload = json.loads(operation_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeError):
                operation_payload = None
            if isinstance(operation_payload, dict):
                candidate_id = operation_payload.get("operation_id")
                if isinstance(candidate_id, str) and candidate_id:
                    logical_operation_id = candidate_id

        # Legacy generated operation IDs were already portable and used the
        # directory name directly.  Keep those checkpoints resumable even if an
        # old operation document is missing or damaged.
        if logical_operation_id is None and process_dir.name.startswith("ragop_"):
            logical_operation_id = process_dir.name
        if logical_operation_id is None:
            continue
        candidates.append((modified, logical_operation_id))
    if not candidates:
        return None
    return max(candidates)[1]
