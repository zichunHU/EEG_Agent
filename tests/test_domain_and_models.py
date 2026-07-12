from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from eeg_agent.config import Settings
from eeg_agent.domain import (
    Observation,
    ObservationStatus,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    RunGoal,
    RunRecord,
    RunStatus,
    VerificationDecision,
    VerificationStatus,
)
from eeg_agent.models import ModelClientError, ModelContext, OpenAICompatibleModelClient


def run_record() -> RunRecord:
    now = datetime.now(UTC)
    return RunRecord(
        run_id="run_abc",
        goal=RunGoal(goal="test"),
        status=RunStatus.CREATED,
        max_turns=20,
        turn_count=0,
        created_at=now,
        updated_at=now,
    )


def test_settings_properties(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path,
            "cors_origins": "http://one, http://two,",
        }
    )
    assert settings.database_path == tmp_path / "eeg_agent.db"
    assert settings.runs_dir == tmp_path / "runs"
    assert settings.parsed_cors_origins == ["http://one", "http://two"]
    assert settings.skills_dir.name == "skills"
    assert settings.matlab_scripts_dir.name == "matlab"
    with pytest.raises(ValidationError):
        Settings(host="0.0.0.0")  # noqa: S104 - verifies public binding is rejected


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"action": "tool"}, "tool_name"),
        ({"action": "ask_user"}, "question"),
        ({"action": "finish"}, "final_response"),
    ],
)
def test_planner_decision_requires_action_fields(payload: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        PlannerDecision(reasoning_summary="reason", **payload)


def test_verifier_requires_question() -> None:
    with pytest.raises(ValidationError, match="question"):
        VerificationDecision(
            status=VerificationStatus.ASK_USER,
            reasoning_summary="missing input",
        )


@pytest.mark.asyncio
async def test_openai_compatible_json_response_and_secret_header() -> None:
    seen_authorization = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_authorization
        seen_authorization = request.headers["Authorization"]
        content = PlannerDecision(
            reasoning_summary="inspect files",
            action=PlanAction.TOOL,
            tool_name="list_workspace",
            expected_observation="files",
            risk_level=RiskLevel.LOW,
        ).model_dump_json()
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"```json\n{content}\n```"}}]},
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModelClient(
        base_url="http://model.test/v1",
        api_key=SecretStr("top-secret"),
        model="test-model",
        retries=1,
        client=http_client,
    )
    decision = await model.plan(ModelContext(run=run_record()))
    assert decision.tool_name == "list_workspace"
    assert seen_authorization == "Bearer top-secret"
    await model.close()
    await http_client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_falls_back_without_response_format() -> None:
    request_bodies: list[dict[str, object]] = []
    verification = VerificationDecision(
        status=VerificationStatus.CONTINUE,
        reasoning_summary="continue",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        request_bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "unsupported"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": verification.model_dump_json()}}]},
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModelClient(
        base_url="http://model.test/v1",
        api_key=None,
        model="test-model",
        retries=2,
        client=http_client,
    )
    result = await model.verify(
        ModelContext(run=run_record()),
        PlannerDecision(
            reasoning_summary="inspect",
            action=PlanAction.TOOL,
            tool_name="list_workspace",
        ),
        Observation(status=ObservationStatus.SUCCESS, content={}),
    )
    assert result.status is VerificationStatus.CONTINUE
    assert len(request_bodies) == 2
    assert "response_format" not in request_bodies[-1]
    await http_client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_rejects_invalid_payload_without_leaking_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model = OpenAICompatibleModelClient(
        base_url="http://model.test/v1",
        api_key=SecretStr("never-show"),
        model="test-model",
        retries=1,
        client=http_client,
    )
    with pytest.raises(ModelClientError) as error:
        await model.plan(ModelContext(run=run_record()))
    assert "never-show" not in str(error.value)
    await http_client.aclose()
