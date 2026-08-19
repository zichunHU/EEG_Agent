from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eeg_agent.domain import ObservationStatus
from eeg_agent.paradigms import default_paradigm_registry
from rag.evidence_policy import aspect_hits_for_text, has_direct_ui_evidence
from rag.integration.literature_aliases import condition_aliases, paradigm_aliases
from rag.integration.projections import dedupe_citations_by_source
from rag.integration.result_queries import build_result_specific_rag_queries
from rag.models import QueryAspect, RunAnalysisContext
from rag.query.query_understanding import EEGQueryAnalyzer


def _step(tool_name: str, result: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        plan=SimpleNamespace(tool_name=tool_name),
        observation=SimpleNamespace(
            status=ObservationStatus.SUCCESS,
            content={"result": result},
        ),
    )


def _context() -> SimpleNamespace:
    erp: dict[str, object] = {
        "reference_condition": "correct_ui",
        "components": [
            {
                "component": "N400",
                "condition": "semantic_error",
                "reference": "correct_ui",
                "mean_difference_uv": -10.02,
                "cohens_d": -0.16,
                "permutation_p_holm": 1.0,
            },
            {
                "component": "P3b_LPC",
                "condition": "missing_information",
                "reference": "correct_ui",
                "mean_difference_uv": -20.99,
                "cohens_d": -0.20,
                "permutation_p_holm": 1.0,
            },
        ],
    }
    tfr: dict[str, object] = {
        "summary": [
            {"channel": "Fz", "condition": "21", "theta_db": 0.53, "alpha_db": -0.64},
            {"channel": "Fz", "condition": "24", "theta_db": 1.00, "alpha_db": -0.05},
        ]
    }
    return SimpleNamespace(
        paradigm=default_paradigm_registry().get("sub03-ui"),
        steps=[_step("analyze_erp", erp), _step("analyze_tfr", tfr)],
        run=SimpleNamespace(goal=SimpleNamespace(goal="解释 UI 错误 ERP/TFR 结果")),
    )


def test_result_specific_planner_builds_small_erp_and_tfr_query_set() -> None:
    queries = build_result_specific_rag_queries(_context(), max_queries=3)

    assert len(queries) == 3
    assert len({item.tag for item in queries}) == 3
    assert sum(item.source == "erp" for item in queries) == 2
    assert sum(item.source == "tfr" for item in queries) == 1
    assert all("do not" in item.query.casefold() for item in queries)
    assert any("semantic violation" in item.query.casefold() for item in queries)
    assert any(item.focus_frequency_bands for item in queries)


def test_ui_condition_aliases_translate_internal_run_ids() -> None:
    semantic = condition_aliases("sub03-ui", "semantic_error", label="语义错误")
    ui = paradigm_aliases("sub03-ui", label="UI 错误类型实验")

    assert "semantic_error" in semantic
    assert "semantic violation" in semantic
    assert "semantic incongruity" in semantic
    assert "interface design flaw" in ui
    assert "human-computer interaction" in ui


def test_query_context_uses_focus_and_aliases_instead_of_all_conditions() -> None:
    context = RunAnalysisContext(
        run_id="run_alias",
        paradigm="sub03-ui",
        paradigm_aliases=["user interface", "human-computer interaction"],
        conditions=["correct_ui", "semantic_error", "structure_error"],
        condition_aliases={
            "correct_ui": ["correct interface"],
            "semantic_error": ["semantic violation", "semantic incongruity"],
            "structure_error": ["structural violation"],
        },
        focus_conditions=["semantic_error", "correct_ui"],
        focus_components=["N400"],
    )

    terms = EEGQueryAnalyzer._context_terms(context)

    assert "semantic violation" in terms
    assert "correct interface" in terms
    assert "N400" in terms
    assert "structure_error" not in terms
    assert "structural violation" not in terms


def test_direct_support_recognizes_interface_error_potential_and_tfr_language() -> None:
    erp_text = (
        "Results showed an EEG error potential during interface design flaws in a user interface."
    )
    tfr_text = (
        "Human-computer interaction results showed theta EEG power changes after interface errors."
    )

    assert QueryAspect.DIRECT_SUPPORT in aspect_hits_for_text(
        erp_text, [QueryAspect.DIRECT_SUPPORT], section_title="Results"
    )
    assert QueryAspect.DIRECT_SUPPORT in aspect_hits_for_text(
        tfr_text, [QueryAspect.DIRECT_SUPPORT], section_title="Results"
    )
    assert has_direct_ui_evidence([erp_text, tfr_text])


def test_report_projection_citations_are_deduplicated_by_source() -> None:
    citations = [
        {
            "citation_id": "cit_a1",
            "source_id": "src_a",
            "passage_id": "p1",
            "title": "Paper A",
        },
        {
            "citation_id": "cit_a2",
            "source_id": "src_a",
            "passage_id": "p2",
            "title": "Paper A",
        },
        {
            "citation_id": "cit_b1",
            "source_id": "src_b",
            "passage_id": "p3",
            "title": "Paper B",
        },
    ]

    deduped = dedupe_citations_by_source(citations)

    assert [item["citation_id"] for item in deduped] == ["cit_a1", "cit_b1"]


@pytest.mark.asyncio
async def test_cross_query_report_citations_reuse_first_source_citation(tmp_path: Path) -> None:
    import json
    from datetime import UTC, datetime

    from eeg_agent.workspace import WorkspaceManager
    from rag.integration.tools import _canonical_report_citations

    run_id = "run_sources"
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run_id)
    prior_path = workspace.artifact_path(run_id, "rag_evidence_step1.json")
    prior_path.write_text(
        json.dumps(
            {
                "citations": [
                    {
                        "citation_id": "cit_first",
                        "source_id": "src_same",
                        "passage_id": "p_old",
                        "title": "Same Paper",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    artifact = SimpleNamespace(
        relative_path="artifacts/rag_evidence_step1.json",
        created_at=datetime.now(UTC),
    )

    class Repo:
        async def list_artifacts(self, _run_id: str) -> list[SimpleNamespace]:
            assert _run_id == run_id
            return [artifact]

    context: Any = SimpleNamespace(run_id=run_id, repository=Repo(), workspace=workspace)
    current = [
        {
            "citation_id": "cit_new_passage",
            "source_id": "src_same",
            "passage_id": "p_new",
            "title": "Same Paper",
        },
        {
            "citation_id": "cit_other",
            "source_id": "src_other",
            "passage_id": "p2",
            "title": "Other Paper",
        },
    ]

    merged = await _canonical_report_citations(context, current)

    assert [item["citation_id"] for item in merged] == ["cit_first", "cit_other"]
