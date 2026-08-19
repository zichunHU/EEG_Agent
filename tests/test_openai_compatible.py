from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from eeg_agent.domain import (
    PlanAction,
    PlannerDecision,
    VerificationDecision,
    VerificationStatus,
)
from eeg_agent.models.base import ModelContext
from eeg_agent.models.openai_compatible import (
    ModelClientError,
    OpenAICompatibleModelClient,
    _vision_probe_data_url,
)


def _planner_payload() -> dict[str, object]:
    return {
        "reasoning_summary": "Continue with ICA.",
        "action": "tool",
        "tool_name": "fit_ica",
        "tool_input": {},
        "risk_level": "medium",
    }


def _verification_payload() -> dict[str, object]:
    return {
        "status": "continue",
        "reasoning_summary": "Continue with the grounded workflow.",
        "missing_requirements": [],
        "question": None,
        "revision_guidance": None,
        "final_response": None,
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


@pytest.mark.asyncio
async def test_rag_query_planner_returns_llm_selected_retrieval_request() -> None:
    requests: list[dict[str, object]] = []
    rag_payload: dict[str, Any] = {
        "reasoning_summary": "Direct UI semantic-incongruity evidence is still missing.",
        "should_retrieve": True,
        "request": {
            "query": "semantic incongruity user interface N400 empirical EEG evidence",
            "purpose": "Find direct empirical evidence for the observed interpretation.",
            "retrieval_strategy": "fast",
            "top_k": 5,
            "focus_conditions": ["semantic_error", "correct_ui"],
            "focus_components": ["N400"],
            "focus_frequency_bands": [],
        },
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(rag_payload)}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="query-planner-model",
            retries=1,
            client=http_client,
        )
        decision = await client.plan_rag_retrieval(
            ModelContext.model_validate({"run": _run_payload()}),
            max_queries_remaining=3,
            retrieval_required=True,
        )

    assert decision.should_retrieve is True
    assert decision.request is not None
    assert decision.request.query == rag_payload["request"]["query"]
    body = requests[0]
    messages = body["messages"]
    assert isinstance(messages, list)
    user_payload = json.loads(messages[1]["content"])
    assert user_payload["max_queries_remaining"] == 3
    assert user_payload["retrieval_required"] is True


@pytest.mark.asyncio
async def test_verifier_accepts_non_openai_structured_content_variants() -> None:
    responses: list[dict[str, object]] = [
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": '<think>internal {"x": 1}</think>\n'},
                            {
                                "type": "text",
                                "text": repr(_verification_payload()),
                            },
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "emit_verification",
                                    "arguments": json.dumps(_verification_payload()),
                                }
                            }
                        ],
                    }
                }
            ]
        },
    ]

    for response_payload in responses:

        async def handler(
            request: httpx.Request,
            payload: dict[str, object] = response_payload,
        ) -> httpx.Response:
            del request
            return httpx.Response(200, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleModelClient(
                base_url="https://models.test/v1",
                api_key=None,
                model="local-compatible-model",
                retries=1,
                client=http_client,
            )
            decision = await client._structured_call(
                output_type=VerificationDecision,
                system="test",
                payload={"context": {}},
            )

        assert decision.status is VerificationStatus.CONTINUE
        assert decision.reasoning_summary == "Continue with the grounded workflow."


@pytest.mark.asyncio
async def test_planner_ignores_native_tool_arguments_and_uses_schema_matching_content() -> None:
    report_arguments = {
        "name": "sub04_analysis_report.md",
        "content": "# report",
        "description": "analysis report",
        "tool_input": {},
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                json.dumps(report_arguments) + "\n" + json.dumps(_planner_payload())
                            ),
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "write_markdown_report",
                                        "arguments": json.dumps(report_arguments),
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="local-compatible-model",
            retries=1,
            client=http_client,
        )
        decision = await client.plan(ModelContext.model_validate({"run": _run_payload()}))

    assert decision.action is PlanAction.TOOL
    assert decision.tool_name == "fit_ica"
    assert decision.reasoning_summary == "Continue with ICA."


@pytest.mark.asyncio
async def test_planner_retries_instead_of_treating_tool_arguments_as_planner_decision() -> None:
    requests: list[dict[str, object]] = []
    report_arguments = {
        "name": "sub04_analysis_report.md",
        "content": "# report",
        "description": "analysis report",
        "tool_input": {},
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "write_markdown_report",
                                            "arguments": json.dumps(report_arguments),
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(_planner_payload())}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="local-compatible-model",
            retries=2,
            client=http_client,
        )
        decision = await client.plan(ModelContext.model_validate({"run": _run_payload()}))

    assert decision.tool_name == "fit_ica"
    assert len(requests) == 2
    retry_messages = requests[1]["messages"]
    assert isinstance(retry_messages, list)
    assert "did not match the supplied schema" in retry_messages[-1]["content"]


@pytest.mark.asyncio
async def test_planner_retries_after_schema_invalid_report_object_in_message_content() -> None:
    requests: list[dict[str, object]] = []
    report_arguments = {
        "name": "sub04_analysis_report.md",
        "content": "# report",
        "description": "analysis report",
        "tool_input": {},
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        content = report_arguments if len(requests) == 1 else _planner_payload()
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(content)}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="local-compatible-model",
            retries=2,
            client=http_client,
        )
        decision = await client.plan(ModelContext.model_validate({"run": _run_payload()}))

    assert decision.tool_name == "fit_ica"
    assert len(requests) == 2


def test_report_bundle_fallback_requires_grounded_analysis() -> None:
    fallback = OpenAICompatibleModelClient._report_bundle_fallback(_report_context_payload())

    assert fallback is not None
    assert fallback["tool_name"] == "assemble_analysis_bundle"
    assert fallback["tool_input"]["dataset_version_id"] == "version_epoch"


@pytest.mark.parametrize(
    "context",
    [
        None,
        {},
        {"active_skills": [{"name": "markdown-report-authoring"}]},
        {
            "active_skills": [{"name": "markdown-report-authoring"}],
            "steps": [
                {
                    "plan": {"tool_name": tool},
                    "observation": {"status": "success"},
                }
                for tool in ("analyze_erp", "analyze_tfr", "analyze_behavior")
            ],
        },
    ],
)
def test_report_bundle_fallback_rejects_incomplete_context(context: object) -> None:
    assert OpenAICompatibleModelClient._report_bundle_fallback(context) is None


@pytest.mark.asyncio
async def test_structured_call_sends_only_valid_visual_data_urls() -> None:
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(_planner_payload())}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="vision-model",
            client=http_client,
        )
        decision = await client._structured_call(
            output_type=PlannerDecision,
            system="test",
            payload={
                "context": {
                    "visual_inputs": [
                        {"data_url": _vision_probe_data_url()},
                        {"data_url": "https://example.test/not-local.png"},
                        "not-an-object",
                    ]
                }
            },
        )

    assert decision.tool_name == "fit_ica"
    content = requests[-1]["messages"]
    assert isinstance(content, list)
    user_content = content[1]["content"]
    assert isinstance(user_content, list)
    assert [item["type"] for item in user_content] == ["text", "image_url"]


@pytest.mark.asyncio
async def test_connection_and_model_catalog_cover_success_and_error_paths() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "z"}, {}, {"id": "a"}]})
        payload = json.loads(request.content)
        content = payload["messages"][0]["content"]
        message = (
            json.dumps({"background_color": "RED", "center_square_color": "blue"})
            if isinstance(content, list)
            else "OK"
        )
        return httpx.Response(
            200,
            json={"model": "resolved-model", "choices": [{"message": {"content": message}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=SecretStr("secret"),
            model="configured-model",
            client=http_client,
        )
        text_result = await client.test_connection()
        vision_result = await client.test_connection(require_vision=True)
        models = await client.list_models()

    assert text_result.model == "resolved-model"
    assert text_result.tested_modalities == ("text",)
    assert vision_result.vision_verified is True
    assert vision_result.tested_modalities == ("text", "image")
    assert models == ["a", "z"]
    assert client._headers()["Authorization"] == "Bearer secret"


@pytest.mark.asyncio
async def test_provider_compatibility_retries_token_and_response_format_parameters() -> None:
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(400, text="unsupported max_completion_tokens")
        if len(requests) == 2:
            return httpx.Response(422, text="response_format is unsupported")
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="compat-model",
            client=http_client,
        )
        response = await client._post_with_compatibility(
            {"response_format": {"type": "json_object"}},
            12,
        )

    assert response.status_code == 200
    assert "max_completion_tokens" in requests[0]
    assert "max_tokens" in requests[1]
    assert "response_format" not in requests[2]


@pytest.mark.asyncio
async def test_model_endpoint_errors_are_wrapped() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": "not-a-list"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"background_color": "red", "center_square_color": "red"}
                            )
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatibleModelClient(
            base_url="https://models.test/v1",
            api_key=None,
            model="broken-model",
            client=http_client,
        )
        with pytest.raises(ModelClientError, match="connection test failed"):
            await client.test_connection(require_vision=True)
        with pytest.raises(ModelClientError, match="Unable to fetch models"):
            await client.list_models()


def test_structured_response_helpers_reject_invalid_provider_shapes() -> None:
    with pytest.raises(TypeError, match="message must be an object"):
        OpenAICompatibleModelClient._parse_structured_response({"choices": [{"message": []}]})
    with pytest.raises(ValueError, match="valid JSON object"):
        OpenAICompatibleModelClient._parse_structured_response(
            {"choices": [{"message": {"content": "not json"}}]}
        )
    with pytest.raises(ValueError, match="content was empty"):
        OpenAICompatibleModelClient._parse_structured_response(
            {"choices": [{"message": {"content": ""}}]}
        )
    with pytest.raises(TypeError, match="must be a JSON object"):
        OpenAICompatibleModelClient._parse_json_object("[1, 2]")
    with pytest.raises(TypeError, match="content must be a string"):
        OpenAICompatibleModelClient._extract_content(
            {"choices": [{"message": {"content": ["not", "text"]}}]}
        )

    assert OpenAICompatibleModelClient._parse_json_object('prefix {"ok": true} suffix') == {
        "ok": True
    }
    assert OpenAICompatibleModelClient._parse_json_object(
        "<think>{\"example\": 1}</think>\n{'ok': True,}"
    ) == {"ok": True}
    assert OpenAICompatibleModelClient._parse_structured_response(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": '{"ok":'},
                            {"type": "text", "text": " true}"},
                        ]
                    }
                }
            ]
        }
    ) == {"ok": True}
    assert OpenAICompatibleModelClient._parse_structured_response({"response": {"ok": True}}) == {
        "ok": True
    }
    assert OpenAICompatibleModelClient._strip_fences("```\nplain\n```") == "plain"
    assert OpenAICompatibleModelClient._strip_fences('```JSON\n{"ok": true}\n```') == (
        '{"ok": true}'
    )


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
