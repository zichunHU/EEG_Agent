from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from conftest import create_run
from eeg_agent.api.schemas import ModelProfileWrite
from eeg_agent.config import Settings
from eeg_agent.domain import RunStatus
from eeg_agent.models import UNSET_API_KEY, ModelProfileStore
from eeg_agent.storage import StateConflictError


@pytest.mark.parametrize("base_url", ["file:///tmp/model", "https://user:pass@example.test/v1"])
def test_model_profile_rejects_unsafe_base_urls(base_url: str) -> None:
    with pytest.raises(ValueError):
        ModelProfileWrite(
            name="unsafe",
            base_url=base_url,
            model="model",
        )


@pytest.mark.asyncio
async def test_profile_store_imports_legacy_environment_once_and_persists_secret(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path,
        model_provider="deepseek",
        model_base_url="https://api.deepseek.com",
        model_name="legacy-model",
        model_api_key=SecretStr("local-secret"),
    )
    store = ModelProfileStore(settings.model_profiles_path, settings)
    await store.initialize()

    profiles = await store.list_profiles()
    assert len(profiles) == 1
    assert profiles[0].name == "现有环境配置"
    assert profiles[0].has_api_key is True
    assert store.active_profile_id == profiles[0].profile_id
    assert "api_key" not in profiles[0].public_dict(active_profile_id=store.active_profile_id)
    if os.name != "nt":
        assert stat.S_IMODE(settings.model_profiles_path.stat().st_mode) == 0o600
    stored = json.loads(settings.model_profiles_path.read_text(encoding="utf-8"))
    assert stored["profiles"][0]["api_key"] == "local-secret"

    reloaded = ModelProfileStore(
        settings.model_profiles_path,
        Settings(data_dir=tmp_path, model_provider="mock"),
    )
    await reloaded.initialize()
    assert (await reloaded.get(profiles[0].profile_id)).model == "legacy-model"


@pytest.mark.asyncio
async def test_profile_store_crud_key_semantics_and_unique_names(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        model_provider="mock",
        model_base_url="https://api.openai.com/v1",
        model_name="gpt-4.1-mini",
        model_api_key=None,
    )
    store = ModelProfileStore(settings.model_profiles_path, settings)
    await store.initialize()
    profile = await store.create(
        name="Local",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen",
        api_key=SecretStr("secret"),
        temperature=0.2,
        max_tokens=1000,
        timeout_seconds=30,
        retries=2,
    )
    retained = await store.update(
        profile.profile_id,
        name="Local",
        base_url=profile.base_url,
        model="qwen2",
        api_key=UNSET_API_KEY,
        temperature=0.3,
        max_tokens=2000,
        timeout_seconds=40,
        retries=3,
    )
    assert retained.has_api_key is True
    cleared = await store.update(
        profile.profile_id,
        name="Local",
        base_url=profile.base_url,
        model="qwen2",
        api_key=None,
        temperature=0.3,
        max_tokens=2000,
        timeout_seconds=40,
        retries=3,
    )
    assert cleared.has_api_key is False
    with pytest.raises(StateConflictError, match="already exists"):
        await store.create(
            name="local",
            base_url=profile.base_url,
            model="other",
            api_key=None,
            temperature=0.2,
            max_tokens=100,
            timeout_seconds=10,
            retries=1,
        )
    await store.set_active(profile.profile_id)
    with pytest.raises(StateConflictError, match="active"):
        await store.delete(profile.profile_id)
    await store.set_active(None)
    await store.delete(profile.profile_id)
    assert await store.list_profiles() == []


@pytest.mark.asyncio
async def test_profile_store_imports_environment_profile_without_activating_over_mock(
    tmp_path: Path,
) -> None:
    settings = Settings(
        data_dir=tmp_path,
        model_provider="mock",
        model_base_url="http://127.0.0.1:8000/v1",
        model_name="local-model",
    )
    store = ModelProfileStore(settings.model_profiles_path, settings)
    await store.initialize()

    profiles = await store.list_profiles()
    assert [(profile.name, profile.model) for profile in profiles] == [
        ("现有环境配置", "local-model")
    ]
    assert store.active_profile_id is None


@pytest.mark.asyncio
async def test_profile_store_reload_handles_unchanged_and_removed_files(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, model_provider="mock")
    uninitialized = ModelProfileStore(settings.model_profiles_path, settings)
    with pytest.raises(RuntimeError, match="not initialized"):
        await uninitialized.reload_if_changed()

    store = ModelProfileStore(settings.model_profiles_path, settings)
    await store.initialize()
    assert await store.reload_if_changed() is False
    profile = await store.create(
        name="temporary",
        base_url="https://example.test/v1",
        model="model",
        api_key=None,
        temperature=0.2,
        max_tokens=1000,
        timeout_seconds=30,
        retries=2,
    )
    await store.set_active(profile.profile_id)
    settings.model_profiles_path.unlink()

    assert await store.reload_if_changed() is True
    assert store.active_profile_id is None
    assert await store.list_profiles() == []


def test_active_profile_mutations_are_blocked_while_a_run_is_active(
    client: TestClient,
) -> None:
    created = client.post(
        "/api/model-profiles",
        json={
            "name": "Active",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "local",
            "temperature": 0.2,
            "max_tokens": 1000,
            "timeout_seconds": 30,
            "retries": 2,
        },
    )
    profile_id = created.json()["profile_id"]
    assert (
        client.put(
            "/api/model-profiles/active",
            json={"profile_id": profile_id},
        ).status_code
        == 200
    )
    run_id = create_run(client)["run"]["run_id"]
    repository = cast(Any, client.app).state.container.repository
    asyncio.run(
        repository.set_run_status(
            run_id,
            RunStatus.QUEUED,
            expected={RunStatus.CREATED},
        )
    )

    blocked_switch = client.put("/api/model-profiles/active", json={"profile_id": None})
    assert blocked_switch.status_code == 409
    blocked_edit = client.put(
        f"/api/model-profiles/{profile_id}",
        json={
            "name": "Active renamed",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "local",
            "temperature": 0.2,
            "max_tokens": 1000,
            "timeout_seconds": 30,
            "retries": 2,
        },
    )
    assert blocked_edit.status_code == 409


def test_model_catalog_reloads_an_externally_activated_profile(
    client: TestClient,
    settings: Settings,
) -> None:
    async def update_from_another_process() -> str:
        external = ModelProfileStore(settings.model_profiles_path, settings)
        await external.initialize()
        profile = await external.create(
            name="Qwen multimodal",
            base_url="https://example.test/v1",
            model="qwen3.6-plus",
            api_key=SecretStr("local-secret"),
            temperature=0.2,
            max_tokens=8000,
            timeout_seconds=60,
            retries=3,
            input_modalities={"text", "image"},
        )
        await external.set_active(profile.profile_id)
        return profile.profile_id

    profile_id = asyncio.run(update_from_another_process())
    catalog = client.get("/api/model-profiles")

    assert catalog.status_code == 200
    body = catalog.json()
    assert body["active_profile_id"] == profile_id
    assert body["runtime"]["profile_id"] == profile_id
    assert body["runtime"]["model"] == "qwen3.6-plus"
