from __future__ import annotations

import json
from pathlib import Path

from rag.checkpoint import (
    OperationCheckpoint,
    latest_resumable_operation,
    operation_storage_key,
    stable_fingerprint,
)
from rag.config import RagSettings
from rag.service import OperationRecorder


def test_harness_operation_id_uses_windows_safe_storage_directory(tmp_path: Path) -> None:
    settings = RagSettings(data_dir=tmp_path / "rag")
    settings.ensure_directories()
    operation_id = "run_7b6a4dd9:step_a8d4b9d6:rag_retrieve"

    recorder = OperationRecorder(
        settings,
        "query",
        operation_id,
        None,
        {"query_length": 12, "top_k": 5},
    )

    assert recorder.operation_id == operation_id
    assert recorder.process_dir.parent == settings.resolved_operation_dir
    assert recorder.process_dir.name == operation_storage_key(operation_id)
    assert ":" not in recorder.process_dir.name
    assert len(recorder.process_dir.name) <= 86

    operation = json.loads((recorder.process_dir / "operation.json").read_text(encoding="utf-8"))
    assert operation["operation_id"] == operation_id
    assert operation["storage_key"] == recorder.process_dir.name


def test_operation_storage_key_is_deterministic_collision_resistant_and_windows_safe() -> None:
    colon_id = "run_x:step_y:rag_retrieve"
    underscore_id = "run_x_step_y_rag_retrieve"

    assert operation_storage_key(colon_id) == operation_storage_key(colon_id)
    assert operation_storage_key(colon_id) != operation_storage_key(underscore_id)
    assert ":" not in operation_storage_key(colon_id)
    assert operation_storage_key("CON") != "CON"
    assert len(operation_storage_key("x" * 200)) <= 86


def test_safe_generated_operation_id_keeps_legacy_directory_name() -> None:
    operation_id = "ragop_20260814_053818_deadbeef"
    assert operation_storage_key(operation_id) == operation_id


def test_latest_resumable_operation_returns_logical_id_not_storage_key(tmp_path: Path) -> None:
    settings = RagSettings(data_dir=tmp_path / "rag")
    settings.ensure_directories()
    operation_id = "run_resume:step_1:rag_retrieve"
    recorder = OperationRecorder(
        settings,
        "query",
        operation_id,
        None,
        {"query_length": 4, "top_k": 2},
    )
    fingerprint = stable_fingerprint({"query": "test"})
    checkpoint = OperationCheckpoint(recorder.process_dir)
    checkpoint.initialize(
        command="query",
        input_fingerprint=fingerprint,
        resume=False,
        initial={"query": "test", "top_k": 2},
    )

    assert latest_resumable_operation(settings, "query", fingerprint) == operation_id
