from __future__ import annotations

import json

import httpx
import pytest

from eeg_agent.domain import PlanAction
from eeg_agent.models.base import ModelContext
from eeg_agent.models.openai_compatible import OpenAICompatibleModelClient


def _planner_payload() -> dict[str, object]:
    return {
        "reasoning_summary": "Continue with ICA.",
        "action": "tool",
        "tool_name": "fit_ica",
        "tool_input": {},
        "risk_level": "medium",
    }


def _report_context_payload() -> dict[str, object]:
    return {
        "active_skills": [{"name": "markdown-report-authoring"}],
        "steps": [
            {
                "plan": {"tool_name": tool},
                "observation": {"status": "success"},
            }
            for tool in ("analyze_erp", "analyze_tfr", "analyze_behavior")
        ],
        "dataset_versions": [{"stage": "epoched", "version_id": "version_epoch"}],
    }


@pytest.mark.asyncio
async def test_planner_recovers_json_from_reasoning_content() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning_content": json.dumps(_planner_payload()),
                        },
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="reasoning-model",
            client=http_client,
        )
        decision = await client.plan(ModelContext.model_validate({"run": _run_payload()}))

    assert decision.action is PlanAction.TOOL
    assert decision.tool_name == "fit_ica"


@pytest.mark.asyncio
async def test_planner_reprompts_after_empty_response() -> None:
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        content = "" if len(requests) == 1 else f"Result: {json.dumps(_planner_payload())}"
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="occasionally-empty-model",
            retries=2,
            client=http_client,
        )
        decision = await client.plan(ModelContext.model_validate({"run": _run_payload()}))

    assert decision.tool_name == "fit_ica"
    assert len(requests) == 2
    second_messages = requests[1]["messages"]
    assert isinstance(second_messages, list)
    assert "previous response was empty" in second_messages[-1]["content"]


def test_report_bundle_fallback_requires_grounded_analysis() -> None:
    fallback = OpenAICompatibleModelClient._report_bundle_fallback(_report_context_payload())

    assert fallback is not None
    assert fallback["tool_name"] == "assemble_analysis_bundle"
    assert fallback["tool_input"]["dataset_version_id"] == "version_epoch"


def _run_payload() -> dict[str, object]:
    return {
        "run_id": "run_test",
        "goal": {
            "goal": "Run ICA.",
            "constraints": {"paradigm_id": "p300-oddball"},
        },
        "status": "running",
        "max_turns": 20,
        "turn_count": 0,
        "created_at": "2026-08-02T00:00:00Z",
        "updated_at": "2026-08-02T00:00:00Z",
    }
