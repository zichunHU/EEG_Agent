from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from rag.integration.context import _select_context_artifacts


def _artifact(name: str, minute: int) -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=f"artifact_{minute}_{name}",
        relative_path=f"artifacts/{name}",
        created_at=datetime(2026, 8, 14, tzinfo=UTC) + timedelta(minutes=minute),
    )


def test_context_selection_excludes_rag_and_report_feedback_artifacts() -> None:
    artifacts = [
        _artifact("erp_a_erp_result.json", 1),
        _artifact("tfr_analyze_result.json", 2),
        _artifact("behavior_a_behavior_result.json", 3),
        _artifact("rag_evidence_step_4.json", 4),
        _artifact("rag_raw_evidence_step_4.json", 5),
        _artifact("rag_claim_check_step_5.json", 6),
        _artifact("report_bindings.json", 7),
        _artifact("manifest.json", 8),
        _artifact("provenance.json", 9),
    ]

    selected = _select_context_artifacts(artifacts)
    names = [item.relative_path for item in selected]

    assert "artifacts/erp_a_erp_result.json" in names
    assert "artifacts/tfr_analyze_result.json" in names
    assert "artifacts/behavior_a_behavior_result.json" in names
    assert not any("rag_" in name for name in names)
    assert "artifacts/report_bindings.json" not in names
    assert "artifacts/manifest.json" not in names
    assert "artifacts/provenance.json" not in names


def test_context_selection_prioritizes_analysis_results_when_many_json_artifacts() -> None:
    artifacts = [_artifact(f"generic_{index}.json", index) for index in range(20)]
    artifacts.extend(
        [
            _artifact("behavior_x_behavior_result.json", 30),
            _artifact("erp_x_erp_result.json", 31),
            _artifact("tfr_analyze_result.json", 32),
            _artifact("parsed_results.json", 33),
        ]
    )

    selected = _select_context_artifacts(artifacts)
    names = {item.relative_path for item in selected}

    assert len(selected) == 12
    assert "artifacts/behavior_x_behavior_result.json" in names
    assert "artifacts/erp_x_erp_result.json" in names
    assert "artifacts/tfr_analyze_result.json" in names
    assert "artifacts/parsed_results.json" in names
