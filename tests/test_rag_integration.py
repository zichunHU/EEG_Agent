from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from eeg_agent.api.container import build_container
from eeg_agent.config import Settings
from eeg_agent.domain import (
    EvidenceMode,
    Observation,
    ObservationStatus,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    RunConstraints,
    RunGoal,
)
from eeg_agent.storage import Repository
from eeg_agent.tools import ToolContext
from eeg_agent.tools.analysis import _literature_report_section, _rag_literature_claims
from eeg_agent.workspace import WorkspaceManager
from rag.integration.acceptance import conditional_rag_completion_gaps
from rag.integration.client import HttpRagClient, LocalRagClient, RagClientError
from rag.integration.policy import decide_rag_use, needs_literature_evidence
from rag.integration.tools import (
    RagRetrieveInput,
    RagRetrieveTool,
    VerifyClaimInput,
    VerifyClaimTool,
)


def evidence_payload(operation_id: str = "run_x:step_x:rag_retrieve") -> dict[str, Any]:
    return {
        "contract_version": "1.1",
        "status": "ready",
        "operation_id": operation_id,
        "query": "Flanker N2 conflict monitoring meaning",
        "normalized_query": "flanker n2 conflict monitoring meaning",
        "route": "scientific_evidence",
        "passages": [
            {
                "passage_id": "passage_1",
                "source_id": "source_1",
                "text": "N2 is commonly studied in conflict-monitoring paradigms.",
                "retrieval_sources": ["fts"],
                "fusion_score": 0.9,
                "source_location": "p. 12",
                "evidence_role": "support",
                "aspect_hits": ["component", "cognitive_interpretation"],
            }
        ],
        "citations": [
            {
                "citation_id": "cit_1",
                "source_id": "source_1",
                "passage_id": "passage_1",
                "title": "N2 and conflict monitoring",
                "locator": "doi:10.0000/example",
                "doi": "10.0000/example",
                "complete": True,
            }
        ],
        "condition_match": {"overall": "matched"},
        "warnings": [],
        "degraded_components": [],
        "aspect_coverage": {"component": 1.0, "cognitive_interpretation": 1.0},
        "index_versions": {"corpus": "v1"},
        "timings": {"total_ms": 20.0},
    }


def test_rag_tool_filter_schema_matches_api_and_rejects_paradigm() -> None:
    """Tool schemas must expose only the API-whitelisted RetrievalFilters fields.

    ``paradigm`` belongs to RunAnalysisContext, not retrieval filters.  Keeping
    the same RetrievalFilters model on both sides prevents the LLM from seeing
    ``filters.paradigm`` as a valid tool argument, and strict validation rejects
    it before any HTTP request can reach the RAG sidecar.
    """

    for input_model in (RagRetrieveInput, VerifyClaimInput):
        schema = input_model.model_json_schema()
        filter_schema = schema["$defs"]["RetrievalFilters"]
        assert set(filter_schema["properties"]) == {
            "document_types",
            "languages",
            "source_ids",
            "section_titles",
        }
        assert "paradigm" not in filter_schema["properties"]
        assert filter_schema["additionalProperties"] is False

    retrieve_schema = RagRetrieveInput.model_json_schema()
    assert set(retrieve_schema["properties"]["retrieval_strategy"]["enum"]) == {
        "fast",
        "graphrag",
    }
    with pytest.raises(ValidationError, match="retrieval_strategy"):
        RagRetrieveInput.model_validate({"query": "N2", "retrieval_strategy": "auto"})

    with pytest.raises(ValidationError, match="paradigm"):
        RagRetrieveInput.model_validate(
            {
                "query": "UI error monitoring ERP evidence",
                "filters": {"paradigm": "sub03-ui"},
            }
        )

    with pytest.raises(ValidationError, match="paradigm"):
        VerifyClaimInput.model_validate(
            {
                "claim": "Frontal theta increases during conflict monitoring.",
                "claim_type": "LITERATURE",
                "filters": {"paradigm": "sub03-ui"},
            }
        )


def test_rag_registration_is_feature_flagged_without_service_initialization() -> None:
    disabled = build_container(Settings(rag_enabled=False))
    assert disabled.rag_client is None
    assert "rag_retrieve" not in {spec.name for spec in disabled.registry.specs()}
    assert "literature-evidence" in {spec.name for spec in disabled.skills.specs()}

    enabled = build_container(Settings(rag_enabled=True, rag_transport="local"))
    assert enabled.rag_client is not None
    rag_specs = {
        spec.name: spec
        for spec in enabled.registry.specs()
        if spec.name in {"rag_retrieve", "verify_claim"}
    }
    assert set(rag_specs) == {"rag_retrieve", "verify_claim"}
    assert {spec.required_skill for spec in rag_specs.values()} == {"literature-evidence"}
    assert "literature-evidence" in {spec.name for spec in enabled.skills.specs()}


def test_rag_policy_is_conditional() -> None:
    assert needs_literature_evidence("解释 Flanker 任务中 N2 增强的含义")
    assert not needs_literature_evidence("读取采样率和通道数")
    decision = decide_rag_use(
        goal="解释 N2 差异意味着什么",
        user_focus="给出文献依据",
        evidence_mode=EvidenceMode.AUTO,
        available_tools={"rag_retrieve"},
        prior_rag_calls=0,
        max_calls_per_run=2,
        already_has_evidence=False,
    )
    assert decision.should_retrieve
    followup = decide_rag_use(
        goal="解释 N2 差异意味着什么",
        user_focus="补充机制关系证据",
        evidence_mode=EvidenceMode.AUTO,
        available_tools={"rag_retrieve"},
        prior_rag_calls=1,
        max_calls_per_run=10,
        already_has_evidence=True,
    )
    assert followup.should_retrieve
    disabled = decide_rag_use(
        goal="解释 N2 差异意味着什么",
        user_focus=None,
        evidence_mode=EvidenceMode.DISABLED,
        available_tools={"rag_retrieve"},
        prior_rag_calls=0,
        max_calls_per_run=2,
        already_has_evidence=False,
    )
    assert not disabled.should_retrieve


@pytest.mark.asyncio
async def test_required_rag_acceptance_is_conditional_and_validates_bindings(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    interpretive_run = SimpleNamespace(
        run_id="run_required",
        goal=RunGoal(
            goal="解释 Flanker N2 差异意味着什么",
            constraints=RunConstraints(
                paradigm_id="sub03-ui",
                evidence_mode=EvidenceMode.REQUIRED,
            ),
        ),
    )
    workspace.ensure_run(interpretive_run.run_id)
    missing = await conditional_rag_completion_gaps(
        run=interpretive_run,
        artifacts=[],
        workspace=workspace,
        rag_available=True,
    )
    assert missing

    evidence_path = workspace.artifact_path(interpretive_run.run_id, "rag_evidence_step_1.json")
    evidence_path.write_text(
        json.dumps(evidence_payload("run_required:step_1:rag_retrieve")),
        encoding="utf-8",
    )
    bindings_path = workspace.artifact_path(interpretive_run.run_id, "report_bindings.json")
    bindings_path.write_text(
        json.dumps(
            {
                "claims": [
                    {
                        "claim_id": "interpretation_1",
                        "claim_text": "N2 可作为冲突加工的谨慎背景解释。",
                        "structured_evidence": [],
                        "visual_evidence": [],
                        "literature_evidence": [{"path": "artifacts/rag_evidence_step_1.json"}],
                        "citation_ids": ["cit_1"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    artifacts = [
        SimpleNamespace(relative_path="artifacts/rag_evidence_step_1.json"),
        SimpleNamespace(relative_path="artifacts/report_bindings.json"),
    ]
    assert not await conditional_rag_completion_gaps(
        run=interpretive_run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
    )

    observational_run = SimpleNamespace(
        run_id="run_observed",
        goal=RunGoal(
            goal="读取 EEG 采样率和通道数",
            constraints=RunConstraints(evidence_mode=EvidenceMode.REQUIRED),
        ),
    )
    workspace.ensure_run(observational_run.run_id)
    assert not await conditional_rag_completion_gaps(
        run=observational_run,
        artifacts=[],
        workspace=workspace,
        rag_available=True,
    )


@pytest.mark.asyncio
async def test_required_rag_acceptance_triggers_for_erp_results_even_with_operational_goal(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run = SimpleNamespace(
        run_id="run_operationalerp",
        goal=RunGoal(
            goal="执行 ERP/TFR 并生成最终分析报告",
            constraints=RunConstraints(
                paradigm_id="sub03-ui",
                evidence_mode=EvidenceMode.REQUIRED,
            ),
        ),
    )
    workspace.ensure_run(run.run_id)
    erp_path = workspace.artifact_path(run.run_id, "erp_demo_result.json")
    erp_path.write_text("{}", encoding="utf-8")
    artifacts = [SimpleNamespace(relative_path="artifacts/erp_demo_result.json")]
    gaps = await conditional_rag_completion_gaps(
        run=run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
    )
    assert gaps == ["A post-analysis RAG retrieval attempt is required before report completion"]


@pytest.mark.asyncio
async def test_required_rag_failure_attempt_does_not_block_report_acceptance(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run = SimpleNamespace(
        run_id="run_ragfailed",
        goal=RunGoal(
            goal="解释 ERP/TFR 结果并生成报告",
            constraints=RunConstraints(paradigm_id="sub03-ui", evidence_mode=EvidenceMode.REQUIRED),
        ),
    )
    workspace.ensure_run(run.run_id)
    failure = {
        "contract_version": "1.1",
        "status": "not_ready",
        "operation_id": f"{run.run_id}:step_1:rag_retrieve",
        "query": "ERP interpretation",
        "normalized_query": "erp interpretation",
        "route": "scientific_evidence",
        "passages": [],
        "citations": [],
        "warnings": ["RAG retrieval failed: index unavailable"],
        "condition_match": {"overall": "not_assessed"},
        "degraded_components": ["rag"],
        "aspect_coverage": {},
        "index_versions": {},
        "timings": {},
    }
    path = workspace.artifact_path(run.run_id, "rag_evidence_step_1.json")
    path.write_text(json.dumps(failure), encoding="utf-8")
    artifacts = [SimpleNamespace(relative_path="artifacts/rag_evidence_step_1.json")]
    assert not await conditional_rag_completion_gaps(
        run=run, artifacts=artifacts, workspace=workspace, rag_available=True
    )


@pytest.mark.asyncio
async def test_local_client_timeout_covers_lazy_service_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LocalRagClient(timeout_seconds=0.01, max_concurrency=1)

    async def slow_get_service() -> Any:
        await __import__("asyncio").sleep(0.05)
        raise AssertionError("timeout should cancel initialization")

    monkeypatch.setattr(client, "_get_service", slow_get_service)
    with pytest.raises(RagClientError, match="exceeded"):
        await client.retrieve(
            query="N2 meaning",
            top_k=1,
            filters=None,
            run_context=None,
            operation_id="run_timeout:step_1:rag_retrieve",
        )


@pytest.mark.asyncio
async def test_http_client_validates_contract_and_keeps_citations() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-RAG-Token"] == "secret"
        assert json.loads(request.content)["retrieval_strategy"] == "fast"
        return httpx.Response(200, json=evidence_payload())

    transport = httpx.MockTransport(handler)
    raw_client = httpx.AsyncClient(base_url="http://rag.test", transport=transport)
    client = HttpRagClient(
        base_url="http://rag.test",
        token=SecretStr("secret"),
        timeout_seconds=1,
        max_concurrency=1,
        client=raw_client,
    )
    result = await client.retrieve(
        query="N2 meaning",
        top_k=6,
        filters=None,
        run_context={"run_id": "run_x"},
        operation_id="run_x:step_x:rag_retrieve",
    )
    assert result["citations"][0]["citation_id"] == "cit_1"
    await raw_client.aclose()


@pytest.mark.asyncio
async def test_http_client_preserves_structured_rag_error_metadata() -> None:
    operation_id = "run_x:step_x:rag_retrieve"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "contract_version": "1.1",
                "status": "failed",
                "error": {
                    "code": "RAG_IO_UNAVAILABLE",
                    "message": "RAG dependency is unavailable",
                    "retryable": True,
                    "operation_id": operation_id,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    raw_client = httpx.AsyncClient(base_url="http://rag.test", transport=transport)
    client = HttpRagClient(
        base_url="http://rag.test",
        token=None,
        timeout_seconds=1,
        max_concurrency=1,
        client=raw_client,
    )
    with pytest.raises(RagClientError) as captured:
        await client.retrieve(
            query="N2 meaning",
            top_k=5,
            filters=None,
            run_context=None,
            operation_id=operation_id,
        )
    error = captured.value
    assert error.code == "RAG_IO_UNAVAILABLE"
    assert error.status_code == 503
    assert error.retryable is True
    assert error.operation_id == operation_id
    assert "[RAG_IO_UNAVAILABLE]" in str(error)
    await raw_client.aclose()


class FakeRagClient:
    async def retrieve(self, **kwargs: Any) -> dict[str, Any]:
        return evidence_payload(kwargs["operation_id"])

    async def verify_claim(self, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("not used")

    async def status(self) -> dict[str, Any]:
        return {"ready": True}

    async def close(self) -> None:
        return None


def test_rag_tool_specs_do_not_advertise_paradigm_as_a_filter() -> None:
    tool = RagRetrieveTool(
        FakeRagClient(),
        timeout_seconds=2,
        max_calls_per_run=2,
        observation_passages=4,
        default_top_k=6,
        max_top_k=12,
    )
    filter_schema = tool.spec.input_schema["$defs"]["RetrievalFilters"]
    assert "paradigm" not in filter_schema["properties"]
    assert filter_schema["additionalProperties"] is False


@pytest.mark.asyncio
async def test_rag_tool_publishes_full_bundle_and_compact_output(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "eeg.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 Flanker N2 差异的含义",
            constraints=RunConstraints(
                paradigm_id="sub03-ui",
                evidence_mode=EvidenceMode.AUTO,
            ),
        ),
        max_turns=10,
        auto_allow_tools=set(),
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="retrieve literature evidence",
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={"query": "Flanker N2 conflict monitoring meaning"},
            risk_level=RiskLevel.LOW,
        ),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(
        run_id=run.run_id,
        step_id=step.step_id,
        repository=repository,
        workspace=workspace,
    )
    tool = RagRetrieveTool(
        FakeRagClient(),
        timeout_seconds=2,
        max_calls_per_run=2,
        observation_passages=4,
        default_top_k=6,
        max_top_k=12,
    )
    output = await tool.execute(
        RagRetrieveInput(query="Flanker N2 conflict monitoring meaning"),
        context,
    )
    assert tool.spec.permission_level.value == "auto"
    assert output.citations[0]["citation_id"] == "cit_1"
    assert output.evidence_artifact_path.startswith("artifacts/rag_evidence_")
    assert output.raw_evidence_artifact_path is not None
    assert output.raw_evidence_artifact_path.startswith("artifacts/rag_raw_evidence_")

    report_file = workspace.resolve_relative(run.run_id, output.evidence_artifact_path)
    report_projection = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_projection["passages"] == []
    assert report_projection["assertions"] == []
    assert report_projection["report_explanation_policy"] == (
        "bounded_cited_excerpts_and_llm_paraphrase"
    )
    assert report_projection["citations"][0]["citation_id"] == "cit_1"
    assert report_projection["evidence_excerpts"][0]["citation_id"] == "cit_1"
    assert report_projection["evidence_excerpts"][0]["excerpt"].startswith("N2")

    raw_file = workspace.resolve_relative(run.run_id, output.raw_evidence_artifact_path)
    full = json.loads(raw_file.read_text(encoding="utf-8"))
    assert full["passages"][0]["text"].startswith("N2")
    artifacts = await repository.list_artifacts(run.run_id)
    assert len([item for item in artifacts if item.artifact_type == "rag_evidence"]) == 1
    assert len([item for item in artifacts if item.artifact_type == "rag_raw_evidence"]) == 1


@pytest.mark.asyncio
async def test_rag_retrieve_failure_returns_nonblocking_not_ready_with_reason(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "eeg.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 ERP 结果",
            constraints=RunConstraints(paradigm_id="sub03-ui", evidence_mode=EvidenceMode.AUTO),
        ),
        max_turns=10,
        auto_allow_tools=set(),
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="retrieve literature evidence",
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={"query": "ERP meaning"},
            risk_level=RiskLevel.LOW,
        ),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)

    class BrokenRagClient(FakeRagClient):
        async def retrieve(self, **kwargs: Any) -> dict[str, Any]:
            raise RagClientError("index unavailable")

    tool = RagRetrieveTool(
        BrokenRagClient(),
        timeout_seconds=2,
        max_calls_per_run=10,
        observation_passages=4,
        default_top_k=6,
        max_top_k=12,
    )
    output = await tool.execute(
        RagRetrieveInput(query="ERP meaning"),
        ToolContext(run.run_id, step.step_id, repository, workspace),
    )

    assert output.rag_status == "not_ready"
    assert output.guardrail == "rag_failure_non_blocking"
    assert any("index unavailable" in item for item in output.warnings)
    failure_path = workspace.resolve_relative(run.run_id, output.evidence_artifact_path)
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["status"] == "not_ready"
    assert failure["passages"] == []
    assert any("index unavailable" in item for item in failure["warnings"])


@pytest.mark.asyncio
async def test_rag_tool_forwards_explicit_graphrag_strategy(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "eeg.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 N2、theta 与认知控制的复杂关系",
            constraints=RunConstraints(paradigm_id="sub03-ui", evidence_mode=EvidenceMode.AUTO),
        ),
        max_turns=10,
        auto_allow_tools=set(),
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="complex relation retrieval",
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={
                "query": "N2 theta cognitive control relation",
                "retrieval_strategy": "graphrag",
            },
            risk_level=RiskLevel.LOW,
        ),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    seen: list[str] = []

    class StrategyClient(FakeRagClient):
        async def retrieve(self, **kwargs: Any) -> dict[str, Any]:
            seen.append(kwargs["retrieval_strategy"])
            return evidence_payload(kwargs["operation_id"])

    tool = RagRetrieveTool(
        StrategyClient(),
        timeout_seconds=2,
        max_calls_per_run=10,
        observation_passages=4,
        default_top_k=6,
        max_top_k=12,
    )
    output = await tool.execute(
        RagRetrieveInput(
            query="N2 theta cognitive control relation",
            retrieval_strategy="graphrag",
        ),
        ToolContext(run.run_id, step.step_id, repository, workspace),
    )
    assert seen == ["graphrag"]
    assert output.retrieval_strategy == "graphrag"


@pytest.mark.asyncio
async def test_verify_claim_budget_exhaustion_degrades_to_skipped(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "eeg.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 theta 认知控制机制",
            constraints=RunConstraints(evidence_mode=EvidenceMode.AUTO),
        ),
        max_turns=10,
        auto_allow_tools=set(),
    )

    for index, tool_name in enumerate(("rag_retrieve", "verify_claim"), start=1):
        prior = await repository.create_step(
            run.run_id,
            PlannerDecision(
                reasoning_summary=f"prior RAG call {index}",
                action=PlanAction.TOOL,
                tool_name=tool_name,
                tool_input={"query": "N2"}
                if tool_name == "rag_retrieve"
                else {"claim": "N2 indexes conflict monitoring"},
                risk_level=RiskLevel.LOW,
            ),
        )
        await repository.update_step(
            prior.step_id,
            observation=Observation(
                status=ObservationStatus.SUCCESS,
                content={"status": "ok"},
            ),
        )

    current = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="verify one more literature claim",
            action=PlanAction.TOOL,
            tool_name="verify_claim",
            tool_input={
                "claim": "Frontal midline theta is related to cognitive control.",
                "claim_type": "LITERATURE",
            },
            risk_level=RiskLevel.LOW,
        ),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    context = ToolContext(
        run_id=run.run_id,
        step_id=current.step_id,
        repository=repository,
        workspace=workspace,
    )
    tool = VerifyClaimTool(
        FakeRagClient(),
        timeout_seconds=2,
        max_calls_per_run=2,
    )

    output = await tool.execute(
        VerifyClaimInput(
            claim="Frontal midline theta is related to cognitive control.",
            claim_type="LITERATURE",
        ),
        context,
    )

    assert output.claim_status == "SKIPPED"
    assert output.guardrail == "call_budget_exhausted"
    assert output.verification_artifact_path.startswith("artifacts/rag_claim_check_")
    assert any("budget exhausted" in warning for warning in output.warnings)
    persisted = json.loads(
        workspace.resolve_relative(run.run_id, output.verification_artifact_path).read_text(
            encoding="utf-8"
        )
    )
    assert persisted["status"] == "skipped"
    assert persisted["guardrail"] == "call_budget_exhausted"
    assert any("budget exhausted" in warning for warning in persisted["warnings"])


def test_report_facing_rag_artifact_renders_bounded_cited_excerpt(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs")
    run_id = "run_reportrag"
    workspace.ensure_run(run_id)
    payload = evidence_payload(f"{run_id}:step_1:rag_retrieve")
    source_wording = payload["passages"][0]["text"]
    payload["passages"] = []
    payload["assertions"] = []
    payload["graph_paths"] = []
    payload["evidence_excerpts"] = [
        {
            "citation_id": "cit_1",
            "title": "N2 and conflict monitoring",
            "excerpt": source_wording,
            "locator": "p. 12",
            "evidence_role": "support",
        }
    ]
    payload["report_explanation_policy"] = "bounded_cited_excerpts_and_llm_paraphrase"
    evidence_path = workspace.artifact_path(run_id, "rag_evidence_step_1.json")
    evidence_path.write_text(json.dumps(payload), encoding="utf-8")
    artifact = SimpleNamespace(
        artifact_id="artifact_rag_1",
        artifact_type="rag_evidence",
        relative_path="artifacts/rag_evidence_step_1.json",
        sha256="abc",
    )
    context: Any = SimpleNamespace(run_id=run_id, workspace=workspace)

    claims = _rag_literature_claims(context, [artifact])
    assert len(claims) == 1
    assert claims[0]["literature_evidence_paths"] == ["artifacts/rag_evidence_step_1.json"]
    assert claims[0]["citation_ids"] == ["cit_1"]

    section = _literature_report_section(context, [artifact])
    assert "文献证据摘要" in section
    assert "RAG 检索状态" in section
    assert "[cit_1]" in section
    assert source_wording in section
    assert "位置：p. 12" in section


@pytest.mark.asyncio
async def test_followup_rag_retrieve_reaches_backend_until_shared_budget_is_exhausted(
    tmp_path: Path,
) -> None:
    repository = Repository(tmp_path / "eeg.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 UI ERP/TFR 结果",
            constraints=RunConstraints(paradigm_id="sub03-ui", evidence_mode=EvidenceMode.REQUIRED),
        ),
        max_turns=20,
        auto_allow_tools=set(),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)

    backend_calls: list[str] = []

    class CountingRagClient(FakeRagClient):
        async def retrieve(self, **kwargs: Any) -> dict[str, Any]:
            backend_calls.append(kwargs["query"])
            return evidence_payload(kwargs["operation_id"])

    tool = RagRetrieveTool(
        CountingRagClient(),
        timeout_seconds=2,
        max_calls_per_run=10,
        observation_passages=4,
        default_top_k=6,
        max_top_k=12,
    )

    # The first ten RAG tool attempts are allowed to reach the backend.  A later
    # retrieval remains Planner-selectable rather than being silently reused.
    last_output = None
    for index in range(1, 11):
        step = await repository.create_step(
            run.run_id,
            PlannerDecision(
                reasoning_summary=f"RAG retrieval {index}",
                action=PlanAction.TOOL,
                tool_name="rag_retrieve",
                tool_input={"query": f"query {index}"},
                risk_level=RiskLevel.LOW,
            ),
        )
        context = ToolContext(run.run_id, step.step_id, repository, workspace)
        last_output = await tool.execute(RagRetrieveInput(query=f"query {index}"), context)
        await repository.update_step(
            step.step_id,
            observation=Observation(
                status=ObservationStatus.SUCCESS,
                content=last_output.model_dump(mode="json"),
            ),
        )

    assert len(backend_calls) == 10
    assert backend_calls[-1] == "query 10"

    overflow_step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="RAG retrieval over budget",
            action=PlanAction.TOOL,
            tool_name="rag_retrieve",
            tool_input={"query": "query 11"},
            risk_level=RiskLevel.LOW,
        ),
    )
    overflow = await tool.execute(
        RagRetrieveInput(query="query 11"),
        ToolContext(run.run_id, overflow_step.step_id, repository, workspace),
    )
    assert len(backend_calls) == 10
    assert overflow.rag_status == "not_ready"
    assert overflow.guardrail == "call_budget_exhausted"
    assert any("budget exhausted" in item for item in overflow.warnings)
    failure_artifact = workspace.resolve_relative(run.run_id, overflow.evidence_artifact_path)
    failure_payload = json.loads(failure_artifact.read_text(encoding="utf-8"))
    assert failure_payload["status"] == "not_ready"
    assert any("budget exhausted" in item for item in failure_payload["warnings"])


@pytest.mark.asyncio
async def test_verify_claim_failure_persists_nonblocking_audit_artifact(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "verify-failure.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(
            goal="解释 ERP 机制",
            constraints=RunConstraints(evidence_mode=EvidenceMode.AUTO),
        ),
        max_turns=10,
        auto_allow_tools=set(),
    )
    step = await repository.create_step(
        run.run_id,
        PlannerDecision(
            reasoning_summary="verify literature claim",
            action=PlanAction.TOOL,
            tool_name="verify_claim",
            tool_input={"claim": "N2 reflects conflict monitoring"},
            risk_level=RiskLevel.LOW,
        ),
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)

    class BrokenVerifyClient(FakeRagClient):
        async def verify_claim(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            raise RagClientError("verifier backend unavailable")

    tool = VerifyClaimTool(
        BrokenVerifyClient(),
        timeout_seconds=2,
        max_calls_per_run=10,
    )
    output = await tool.execute(
        VerifyClaimInput(claim="N2 reflects conflict monitoring"),
        ToolContext(run.run_id, step.step_id, repository, workspace),
    )

    assert output.claim_status == "SKIPPED"
    assert output.guardrail == "rag_failure_non_blocking"
    assert output.verification_artifact_path.startswith("artifacts/rag_claim_check_")
    payload = json.loads(
        workspace.resolve_relative(run.run_id, output.verification_artifact_path).read_text(
            encoding="utf-8"
        )
    )
    assert payload["status"] == "skipped"
    assert payload["guardrail"] == "rag_failure_non_blocking"
    assert "verifier backend unavailable" in payload["warnings"][0]


@pytest.mark.asyncio
async def test_acceptance_requires_rag_attempt_after_latest_successful_analysis(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceManager(tmp_path / "runs-post-analysis")
    run = SimpleNamespace(
        run_id="run_postanalysis",
        goal=RunGoal(
            goal="执行 ERP 并生成解释报告",
            constraints=RunConstraints(evidence_mode=EvidenceMode.AUTO),
        ),
    )
    workspace.ensure_run(run.run_id)
    pre_path = workspace.artifact_path(run.run_id, "rag_evidence_pre.json")
    pre_path.write_text(
        json.dumps(
            {
                "status": "not_ready",
                "warnings": ["pre-analysis diagnostic only"],
                "citations": [],
            }
        ),
        encoding="utf-8",
    )
    artifacts = [
        SimpleNamespace(
            relative_path="artifacts/erp_demo_result.json",
            created_by_step="step_analysis",
        ),
        SimpleNamespace(
            relative_path="artifacts/rag_evidence_pre.json",
            created_by_step="step_rag_pre",
        ),
    ]
    steps = [
        SimpleNamespace(
            step_id="step_rag_pre",
            sequence=1,
            plan=SimpleNamespace(tool_name="rag_retrieve"),
            observation=Observation(status=ObservationStatus.SUCCESS, content={}),
        ),
        SimpleNamespace(
            step_id="step_analysis",
            sequence=2,
            plan=SimpleNamespace(tool_name="analyze_erp"),
            observation=Observation(status=ObservationStatus.SUCCESS, content={}),
        ),
    ]

    gaps = await conditional_rag_completion_gaps(
        run=run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
        steps=steps,
    )
    assert gaps == ["A post-analysis RAG retrieval attempt is required before report completion"]

    post_path = workspace.artifact_path(run.run_id, "rag_evidence_post.json")
    post_path.write_text(
        json.dumps(
            {
                "status": "not_ready",
                "warnings": ["index unavailable"],
                "citations": [],
            }
        ),
        encoding="utf-8",
    )
    artifacts.append(
        SimpleNamespace(
            relative_path="artifacts/rag_evidence_post.json",
            created_by_step="step_rag_post",
        )
    )
    steps.append(
        SimpleNamespace(
            step_id="step_rag_post",
            sequence=3,
            plan=SimpleNamespace(tool_name="rag_retrieve"),
            observation=Observation(status=ObservationStatus.SUCCESS, content={}),
        )
    )

    assert not await conditional_rag_completion_gaps(
        run=run,
        artifacts=artifacts,
        workspace=workspace,
        rag_available=True,
        steps=steps,
    )
