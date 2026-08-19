from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import Settings
from rag.integration.client import HttpRagClient


def _http_rag_settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": True,
            "rag_transport": "http",
            "rag_api_base_url": "http://127.0.0.1:8020",
        }
    )


def _rag_capability(client: TestClient) -> dict[str, object]:
    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    return next(item for item in capabilities.json() if item["name"] == "rag")


def test_rag_http_capability_and_status_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ready_status(self: HttpRagClient) -> dict[str, object]:
        del self
        return {"ready": True, "detail": "index ready"}

    monkeypatch.setattr(HttpRagClient, "status", ready_status)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        capability = _rag_capability(client)
        assert capability["status"] == "available"
        assert "via http" in str(capability["detail"])

        status = client.get("/api/rag/status")
        assert status.status_code == 200
        assert status.json() == {
            "enabled": True,
            "transport": "http",
            "ready": True,
            "detail": "index ready",
        }


def test_rag_http_capability_reports_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def not_ready_status(self: HttpRagClient) -> dict[str, object]:
        del self
        return {"ready": False, "detail": "index building"}

    monkeypatch.setattr(HttpRagClient, "status", not_ready_status)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        capability = _rag_capability(client)
        assert capability == {
            "name": "rag",
            "status": "unavailable",
            "detail": "RAG client exists but the evidence service is not ready.",
        }


def test_rag_http_status_failure_is_reported_without_breaking_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failed_status(self: HttpRagClient) -> dict[str, object]:
        del self
        raise RuntimeError("sidecar unavailable")

    monkeypatch.setattr(HttpRagClient, "status", failed_status)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        capability = _rag_capability(client)
        assert capability == {
            "name": "rag",
            "status": "unavailable",
            "detail": "RAG client exists but the evidence service is unavailable.",
        }

        status = client.get("/api/rag/status")
        assert status.status_code == 200
        assert status.json() == {
            "enabled": True,
            "transport": "http",
            "ready": False,
            "detail": "sidecar unavailable",
        }


def test_rag_retrieve_probe_disabled_returns_structured_result(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": False,
            "rag_transport": "http",
            "rag_api_base_url": "http://127.0.0.1:8020",
        }
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/rag/test-retrieve", json={})

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is False
    assert payload["reachable"] is False
    assert payload["enabled"] is False
    assert payload["transport"] == "http"
    assert payload["upstream"] == "http://127.0.0.1:8020/v1/retrieve"


def test_rag_retrieve_probe_uses_http_client_and_validates_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    async def retrieve(self: HttpRagClient, **kwargs: object) -> dict[str, object]:
        del self
        captured.update(kwargs)
        return {
            "status": "ready",
            "passages": [{"passage_id": "p1"}],
            "citations": [{"citation_id": "c1"}],
            "warnings": ["diagnostic warning"],
        }

    monkeypatch.setattr(HttpRagClient, "retrieve", retrieve)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        bad = client.post(
            "/api/rag/test-retrieve",
            json={"run_context": {"source": "invalid-field"}},
        )
        assert bad.status_code == 422

        response = client.post(
            "/api/rag/test-retrieve",
            json={
                "query": "N2 conflict monitoring",
                "top_k": 2,
                "retrieval_strategy": "fast",
                "filters": {"languages": ["en"]},
                "run_context": {"run_id": "run_probe123"},
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["reachable"] is True
    assert payload["transport"] == "http"
    assert payload["upstream"] == "http://127.0.0.1:8020/v1/retrieve"
    assert payload["retrieve_status"] == "ready"
    assert captured["run_context"] == {
        "run_id": "run_probe123",
        "paradigm": None,
        "paradigm_aliases": [],
        "conditions": [],
        "condition_aliases": {},
        "focus_conditions": [],
        "focus_components": [],
        "focus_frequency_bands": [],
        "erp_results": {},
        "tfr_results": {},
        "statistics": {},
        "electrodes_or_rois": [],
        "time_windows": [],
        "preprocessing": {},
        "behavioral_results": {},
        "data_quality": {},
        "source_artifact_ids": [],
    }


def test_rag_retrieve_probe_preserves_http_failure_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.integration.client import RagClientError

    async def retrieve(self: HttpRagClient, **kwargs: object) -> dict[str, object]:
        del self, kwargs
        raise RagClientError(
            "RAG HTTP 503 [RAG_IO_UNAVAILABLE] for /v1/retrieve: index unavailable",
            code="RAG_IO_UNAVAILABLE",
            status_code=503,
            retryable=True,
        )

    monkeypatch.setattr(HttpRagClient, "retrieve", retrieve)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        response = client.post("/api/rag/test-retrieve", json={})

    payload = response.json()
    assert payload["ok"] is False
    assert payload["reachable"] is True
    assert payload["error_code"] == "RAG_IO_UNAVAILABLE"
    assert payload["http_status"] == 503
    assert payload["retryable"] is True


def test_rag_retrieve_probe_supports_local_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.integration.client import LocalRagClient

    async def retrieve(self: LocalRagClient, **kwargs: object) -> dict[str, object]:
        del self, kwargs
        return {
            "status": "partial",
            "passages": [],
            "citations": [{"citation_id": "c-local"}],
            "warnings": [],
        }

    async def status(self: LocalRagClient) -> dict[str, object]:
        del self
        return {"ready": True}

    monkeypatch.setattr(LocalRagClient, "retrieve", retrieve)
    monkeypatch.setattr(LocalRagClient, "status", status)
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": True,
            "rag_transport": "local",
        }
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/rag/test-retrieve", json={"include_bundle": True})

    payload = response.json()
    assert payload["ok"] is True
    assert payload["reachable"] is True
    assert payload["transport"] == "local"
    assert payload["upstream"] == "local://RagService.retrieve"
    assert payload["retrieve_status"] == "partial"
    assert payload["bundle"]["citations"][0]["citation_id"] == "c-local"


def test_rag_sidecar_shared_token_requires_non_empty_secret() -> None:
    from pydantic import SecretStr

    from rag.api.auth import validate_auth_configuration
    from rag.api.config import RagApiSettings

    with pytest.raises(RuntimeError, match="shared token is required"):
        validate_auth_configuration(
            RagApiSettings(authentication_mode="shared_token", shared_token=None)
        )
    with pytest.raises(RuntimeError, match="shared token is required"):
        validate_auth_configuration(
            RagApiSettings(
                authentication_mode="shared_token",
                shared_token=SecretStr("   "),
            )
        )

    validate_auth_configuration(
        RagApiSettings(
            authentication_mode="shared_token",
            shared_token=SecretStr("12345678abc"),
        )
    )


def test_rag_retrieve_probe_reports_not_ready_without_treating_transport_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def retrieve(self: HttpRagClient, **kwargs: object) -> dict[str, object]:
        del self, kwargs
        return {
            "status": "not_ready",
            "passages": [],
            "citations": [],
            "warnings": ["index building"],
        }

    monkeypatch.setattr(HttpRagClient, "retrieve", retrieve)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        response = client.post("/api/rag/test-retrieve", json={})

    payload = response.json()
    assert payload["ok"] is True
    assert payload["reachable"] is True
    assert payload["retrieve_status"] == "not_ready"
    assert payload["warnings"] == ["index building"]
    assert "reported not_ready" in payload["detail"]


def test_rag_retrieve_probe_sanitizes_unexpected_client_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def retrieve(self: HttpRagClient, **kwargs: object) -> dict[str, object]:
        del self, kwargs
        raise ValueError("malformed diagnostic response")

    monkeypatch.setattr(HttpRagClient, "retrieve", retrieve)
    with TestClient(create_app(_http_rag_settings(tmp_path))) as client:
        response = client.post("/api/rag/test-retrieve", json={})

    payload = response.json()
    assert payload["ok"] is False
    assert payload["reachable"] is False
    assert payload["error_code"] is None
    assert "ValueError" in payload["detail"]


def test_rag_runtime_switch_hot_toggles_tools_skills_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ready_status(self: HttpRagClient) -> dict[str, object]:
        del self
        return {"ready": True, "detail": "runtime ready"}

    monkeypatch.setattr(HttpRagClient, "status", ready_status)
    settings = Settings.model_validate(
        {
            "data_dir": tmp_path / ".data",
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": False,
            "rag_transport": "http",
            "rag_api_base_url": "http://127.0.0.1:8020",
        }
    )

    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container
        assert client.get("/api/rag/status").json()["enabled"] is False
        assert container.registry.get("rag_retrieve") is None
        disabled_skills = client.get("/api/skills").json()
        assert all(skill["name"] != "literature-evidence" for skill in disabled_skills)
        assert client.get("/api/skills/literature-evidence").status_code == 404

        enabled = client.put("/api/rag/settings", json={"enabled": True})
        assert enabled.status_code == 200, enabled.text
        assert enabled.json()["enabled"] is True
        assert enabled.json()["ready"] is True
        assert container.registry.get("rag_retrieve") is not None
        assert container.registry.get("verify_claim") is not None
        enabled_skills = client.get("/api/skills").json()
        assert any(skill["name"] == "literature-evidence" for skill in enabled_skills)

        disabled = client.put("/api/rag/settings", json={"enabled": False})
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["enabled"] is False
        assert container.registry.get("rag_retrieve") is None
        assert container.registry.get("verify_claim") is None
        probe = client.post("/api/rag/test-retrieve", json={}).json()
        assert probe["enabled"] is False
        assert probe["reachable"] is False

    persisted = (settings.data_dir / "runtime-settings.json").read_text(encoding="utf-8")
    assert '"rag_enabled": false' in persisted


def test_rag_runtime_switch_persisted_override_is_applied_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ready_status(self: HttpRagClient) -> dict[str, object]:
        del self
        return {"ready": True, "detail": "runtime ready"}

    monkeypatch.setattr(HttpRagClient, "status", ready_status)
    data_dir = tmp_path / ".data"
    first = Settings.model_validate(
        {
            "data_dir": data_dir,
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": False,
            "rag_transport": "http",
        }
    )
    with TestClient(create_app(first)) as client:
        response = client.put("/api/rag/settings", json={"enabled": True})
        assert response.status_code == 200
        assert response.json()["enabled"] is True

    restarted = Settings.model_validate(
        {
            "data_dir": data_dir,
            "model_provider": "mock",
            "matlab_executable": tmp_path / "missing-matlab",
            "eeglab_root": None,
            "rag_enabled": False,
            "rag_transport": "http",
        }
    )
    app = create_app(restarted)
    with TestClient(app) as client:
        status = client.get("/api/rag/status")
        assert status.status_code == 200
        assert status.json()["enabled"] is True
        assert app.state.container.registry.get("rag_retrieve") is not None
