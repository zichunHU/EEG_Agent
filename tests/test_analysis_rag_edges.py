from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eeg_agent.tools.analysis import (
    _citation_ids_from_artifacts,
    _literature_report_section,
    _load_narrative_evidence,
    _markdown_report,
    _rag_literature_claims,
)
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


def _artifact(path: str, artifact_type: str = "rag_evidence") -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id=f"artifact_{Path(path).stem}",
        artifact_type=artifact_type,
        relative_path=path,
        sha256="a" * 64,
    )


def _write(
    workspace: WorkspaceManager, run_id: str, name: str, payload: object, *, raw: bool = False
) -> str:
    path = workspace.artifact_path(run_id, name)
    if raw:
        path.write_text(str(payload), encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return f"artifacts/{name}"


def test_literature_report_section_handles_malformed_duplicate_and_claim_check_evidence(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run_id = "run_analysiscov"
    workspace.ensure_run(run_id)
    context: Any = SimpleNamespace(run_id=run_id, workspace=workspace)

    assert _literature_report_section(context, []) == ""

    invalid_json = _write(workspace, run_id, "rag_evidence_invalid.json", "{", raw=True)
    non_object = _write(workspace, run_id, "rag_evidence_list.json", [1, 2])
    break_loops = _write(
        workspace,
        run_id,
        "rag_evidence_break.json",
        {
            "status": "degraded",
            "route": "scientific_evidence",
            "query": "q",
            "citations": ["not-a-dict"],
            "assertions": ["not-a-dict"],
            "passages": ["not-a-dict"],
        },
    )
    complex_path = _write(
        workspace,
        run_id,
        "rag_evidence_complex.json",
        {
            "status": "ready",
            "route": "scientific_evidence",
            "query": "N2\n" + "x" * 400,
            "citations": [
                {"title": "missing id"},
                {
                    "citation_id": "cit_1",
                    "passage_id": "p1",
                    "title": "Paper one",
                    "locator": "p. 7",
                    "doi": "10.1/example",
                },
                {
                    "citation_id": "cit_1",
                    "passage_id": "p1",
                    "title": "duplicate",
                },
                {
                    "citation_id": "cit_2",
                    "passage_id": "p2",
                    "title": "Paper two",
                },
            ],
            "assertions": [
                {"assertion_id": "empty"},
                {
                    "assertion_id": "a1",
                    "passage_id": "p1",
                    "subject": "N2",
                    "predicate": "relates to",
                    "object": "conflict monitoring",
                    "condition_comparison": "Flanker incongruent > congruent",
                    "limitations": "task dependent",
                },
                {
                    "assertion_id": "a1",
                    "passage_id": "p1",
                    "subject": "duplicate",
                },
                {
                    "assertion_id": "a2",
                    "subject": "theta",
                    "predicate": "may reflect",
                    "object": "control",
                },
            ],
            "passages": [
                {"passage_id": 123, "text": "bad id"},
                {"passage_id": "empty", "text": ""},
                {"passage_id": "p1", "text": "A" * 500},
                {"passage_id": "p1", "text": "duplicate passage"},
                {"passage_id": "p2", "text": "Short evidence."},
            ],
            "evidence_excerpts": [
                {
                    "citation_id": "cit_1",
                    "title": "Paper *one* <script>",
                    "excerpt": "A" * 750,
                    "section_title": "Results",
                    "locator": "p. 7",
                    "evidence_role": "support",
                },
                {
                    "citation_id": "cit_1",
                    "title": "duplicate",
                    "excerpt": "duplicate excerpt",
                },
                {
                    "citation_id": "missing",
                    "title": "uncited",
                    "excerpt": "must not render",
                },
                {
                    "citation_id": "cit_2",
                    "title": "Paper two",
                    "excerpt": "Short evidence.",
                },
            ],
            "warnings": ["weak condition match", ""],
            "degraded_components": ["graph"],
            "condition_match": {
                "overall": "partial",
                "details": ["different ROI", ""],
            },
        },
    )
    claim_invalid = _write(workspace, run_id, "rag_claim_check_invalid.json", "{", raw=True)
    claim_list = _write(workspace, run_id, "rag_claim_check_list.json", [1])
    claim_valid = _write(
        workspace,
        run_id,
        "rag_claim_check_valid.json",
        {
            "claim": "N2 indexes conflict monitoring",
            "status": "partially_supported",
            "recommended_revision": "Use cautious wording",
            "citations": [
                "bad",
                {"citation_id": ""},
                {"citation_id": "cit_1", "title": "already seen"},
                {
                    "citation_id": "cit_3",
                    "title": "Verifier source",
                    "locator": "sec. 3",
                    "doi": "10.3/verifier",
                },
            ],
        },
    )
    artifacts = [
        _artifact(invalid_json),
        _artifact(non_object),
        _artifact(break_loops),
        _artifact(complex_path),
        _artifact(claim_invalid),
        _artifact(claim_list),
        _artifact(claim_valid),
    ]

    section = _literature_report_section(context, artifacts)
    assert "文献证据摘要" in section
    assert "RAG 检索状态" in section
    assert "专业知识与解释线索" not in section
    assert "检索到的原文证据摘要" not in section
    assert "关键解释校验" in section
    assert "RAG 失败、降级与限制" in section
    assert "Short evidence." in section
    assert "duplicate excerpt" not in section
    assert "must not render" not in section
    assert "Paper \\*one\\* &lt;script&gt;" in section
    assert "A" * 700 not in section
    assert "conflict monitoring" not in section.split("### 关键解释校验")[0]
    assert "可追溯引用" in section
    assert "cit_1" in section
    assert "cit_2" in section
    assert "cit_3" in section
    assert "Use cautious wording" in section
    assert "degraded components: graph" in section
    assert "condition match: different ROI" in section
    assert "…" in section


def test_rag_literature_claims_and_citation_id_reader_ignore_bad_artifacts(tmp_path: Path) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run_id = "run_claimcov"
    workspace.ensure_run(run_id)
    context: Any = SimpleNamespace(run_id=run_id, workspace=workspace)

    bad_json = _write(workspace, run_id, "rag_evidence_bad.json", "{", raw=True)
    non_dict = _write(workspace, run_id, "rag_evidence_array.json", [])
    bad_citations = _write(
        workspace,
        run_id,
        "rag_evidence_badcitations.json",
        {"status": "ready", "citations": "not-a-list"},
    )
    no_ids = _write(
        workspace,
        run_id,
        "rag_evidence_noids.json",
        {"status": "ready", "citations": [{"title": "no id"}]},
    )
    good = _write(
        workspace,
        run_id,
        "rag_evidence_good.json",
        {
            "status": "ready",
            "condition_match": "unexpected-shape",
            "citations": [
                {"citation_id": "cit_a"},
                {"citation_id": "cit_a"},
                {"citation_id": "cit_b"},
                4,
            ],
        },
    )
    not_rag = _write(workspace, run_id, "ordinary.json", {"citations": [{"citation_id": "x"}]})
    artifacts = [
        _artifact(bad_json),
        _artifact(non_dict),
        _artifact(bad_citations),
        _artifact(no_ids),
        _artifact(good),
        _artifact(not_rag, "json"),
    ]
    claims = _rag_literature_claims(context, artifacts)
    assert len(claims) == 1
    assert claims[0]["citation_ids"] == ["cit_a", "cit_b"]
    assert "condition_match=not_assessed" in claims[0]["text"]

    malformed = _write(workspace, run_id, "citations_malformed.json", "{", raw=True)
    payload_list = _write(workspace, run_id, "citations_list.json", [])
    citations_string = _write(workspace, run_id, "citations_string.json", {"citations": "bad"})
    ids = _citation_ids_from_artifacts(
        context,
        [malformed, payload_list, citations_string, good],
    )
    assert ids == {"cit_a", "cit_b"}


def test_narrative_evidence_covers_string_fallback_literature_and_citation_validation(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run_id = "run_narrativecov"
    workspace.ensure_run(run_id)
    context: Any = SimpleNamespace(run_id=run_id, workspace=workspace)

    report_path = _write(workspace, run_id, "report.md", "# Narrative", raw=True)
    epoch_path = _write(workspace, run_id, "epoch_apply_result.json", {"ok": True})
    rag_path = _write(
        workspace,
        run_id,
        "rag_evidence_current.json",
        {"citations": [{"citation_id": "cit_ok"}]},
    )
    ordinary_path = _write(
        workspace, run_id, "ordinary.json", {"citations": [{"citation_id": "cit_x"}]}
    )
    artifacts = [
        _artifact(report_path, "md"),
        _artifact(epoch_path, "json"),
        _artifact(rag_path, "rag_evidence"),
        _artifact(ordinary_path, "json"),
    ]

    def result(name: str, claims: list[object]) -> str:
        path = _write(workspace, run_id, name, {"claims": claims})
        artifacts.append(_artifact(path, "json"))
        return path

    bad_string = result(
        "claims_bad_string.json",
        [{"text": "x", "structured_evidence_paths": [123]}],
    )
    with pytest.raises(WorkspaceError, match="must be strings"):
        _load_narrative_evidence(context, artifacts, report_path, bad_string)

    fallback_result = result(
        "claims_fallback.json",
        [{"text": "ERP was not executed"}],
    )
    narrative, claims = _load_narrative_evidence(context, artifacts, report_path, fallback_result)
    assert narrative == "# Narrative"
    assert claims[0]["structured_evidence_paths"] == [epoch_path]

    non_rag_literature = result(
        "claims_non_rag.json",
        [{"text": "x", "literature_evidence_paths": [ordinary_path]}],
    )
    with pytest.raises(WorkspaceError, match="current-Run RAG"):
        _load_narrative_evidence(context, artifacts, report_path, non_rag_literature)

    citation_without_literature = result(
        "claims_citation_without_rag.json",
        [{"text": "x", "structured_evidence_paths": [epoch_path], "citation_ids": ["cit_ok"]}],
    )
    with pytest.raises(WorkspaceError, match="Citation IDs require"):
        _load_narrative_evidence(context, artifacts, report_path, citation_without_literature)

    missing_citation = result(
        "claims_missing_citation.json",
        [
            {
                "text": "x",
                "literature_evidence_paths": [rag_path],
                "citation_ids": ["cit_missing"],
            }
        ],
    )
    with pytest.raises(WorkspaceError, match="citation IDs absent"):
        _load_narrative_evidence(context, artifacts, report_path, missing_citation)

    valid = result(
        "claims_valid_rag.json",
        [
            {
                "text": "Use literature cautiously",
                "structured_evidence_paths": [epoch_path],
                "literature_evidence_paths": [rag_path],
                "citation_ids": ["cit_ok", "cit_ok"],
            }
        ],
    )
    _, claims = _load_narrative_evidence(context, artifacts, report_path, valid)
    assert claims[0]["citation_ids"] == ["cit_ok"]


def test_markdown_report_always_keeps_deterministic_rag_failure_audit() -> None:
    report = _markdown_report(
        "EEG report",
        SimpleNamespace(name="Flanker", paradigm_id="flanker", config_hash="abc"),  # type: ignore[arg-type]
        "version_1",
        [],
        [],
        [],
        {"claims": []},
        [],
        narrative=(
            "## 文献证据与专业解释\n\n模型使用自己的语言解释检索证据，但遗漏了后端失败详情。"
        ),
        literature_section=(
            "### RAG 检索状态\n\n"
            "- rag_evidence_x.json：status=not_ready\n\n"
            "### RAG 失败、降级与限制\n\n"
            "- RAG retrieval failed: index unavailable"
        ),
    )

    assert "模型使用自己的语言解释检索证据" in report
    assert "## RAG 文献证据与检索审计" in report
    assert "RAG retrieval failed: index unavailable" in report


def test_literature_report_section_surfaces_unpersisted_rag_executor_failure(
    tmp_path: Path,
) -> None:
    from eeg_agent.domain import Observation, ObservationStatus

    workspace = WorkspaceManager(tmp_path / "runs")
    run_id = "run_ragouterfail"
    workspace.ensure_run(run_id)
    context: Any = SimpleNamespace(run_id=run_id, workspace=workspace)
    steps = [
        SimpleNamespace(
            step_id="step_9",
            plan=SimpleNamespace(tool_name="rag_retrieve"),
            observation=Observation(
                status=ObservationStatus.ERROR,
                error_code="tool_timeout",
                message="Tool exceeded 125 seconds",
            ),
        )
    ]

    section = _literature_report_section(context, [], steps=steps)

    assert "executor_error" in section
    assert "tool_timeout" in section
    assert "Tool exceeded 125 seconds" in section
    assert "RAG 失败、降级与限制" in section
