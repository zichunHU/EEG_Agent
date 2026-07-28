"""Persistent local profiles for OpenAI-compatible model endpoints."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from eeg_agent.config import Settings
from eeg_agent.storage import NotFoundError, StateConflictError


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str
    name: str
    base_url: str
    model: str
    api_key: SecretStr | None = None
    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(ge=1, le=384_000)
    timeout_seconds: float = Field(gt=0, le=600)
    retries: int = Field(ge=1, le=10)
    input_modalities: set[Literal["text", "image"]] = {"text"}
    verified_modalities: set[Literal["text", "image"]] = Field(default_factory=set)
    last_verified_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key and self.api_key.get_secret_value())

    def public_dict(self, *, active_profile_id: str | None) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "has_api_key": self.has_api_key,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "retries": self.retries,
            "input_modalities": sorted(self.input_modalities),
            "verified_modalities": sorted(self.verified_modalities),
            "last_verified_at": self.last_verified_at,
            "is_active": self.profile_id == active_profile_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class _UnsetApiKey:
    pass


UNSET_API_KEY: Final = _UnsetApiKey()


class ModelProfileStore:
    """Atomic JSON persistence; secrets never leave this boundary in public DTOs."""

    def __init__(self, path: Path, settings: Settings) -> None:
        self.path = path
        self._settings = settings
        self._profiles: dict[str, ModelProfile] = {}
        self._active_profile_id: str | None = None
        self._lock = asyncio.Lock()
        self._initialized = False
        self._persisted_signature: tuple[int, int, int, int] | None = None

    @property
    def active_profile_id(self) -> str | None:
        return self._active_profile_id

    async def initialize(self) -> None:
        async with self._lock:
            if self._initialized:
                return
            if self.path.is_file():
                payload = await asyncio.to_thread(self._read_payload)
                self._load_payload(payload)
                self._persisted_signature = await asyncio.to_thread(self._path_signature)
            elif self._has_environment_seed():
                profile = self._profile_from_settings()
                self._profiles[profile.profile_id] = profile
                if self._settings.model_provider in {"deepseek", "openai_compatible"}:
                    self._active_profile_id = profile.profile_id
                await asyncio.to_thread(self._write_payload)
            self._initialized = True

    async def reload_if_changed(self) -> bool:
        """Reload an atomic profile file changed by another local process."""

        async with self._lock:
            if not self._initialized:
                raise RuntimeError("Model profile store is not initialized")
            signature = await asyncio.to_thread(self._path_signature)
            if signature == self._persisted_signature:
                return False
            if signature is None:
                self._profiles = {}
                self._active_profile_id = None
            else:
                payload = await asyncio.to_thread(self._read_payload)
                self._load_payload(payload)
            self._persisted_signature = await asyncio.to_thread(self._path_signature)
            return True

    async def list_profiles(self) -> list[ModelProfile]:
        async with self._lock:
            return sorted(self._profiles.values(), key=lambda item: item.created_at)

    async def get(self, profile_id: str) -> ModelProfile:
        async with self._lock:
            return self._get(profile_id)

    async def create(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: SecretStr | None,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        retries: int,
        input_modalities: set[Literal["text", "image"]] | None = None,
    ) -> ModelProfile:
        async with self._lock:
            self._ensure_unique_name(name)
            now = datetime.now(UTC)
            profile = ModelProfile(
                profile_id=f"profile_{uuid4().hex}",
                name=name,
                base_url=base_url,
                model=model,
                api_key=_clean_key(api_key),
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                retries=retries,
                input_modalities=input_modalities or {"text"},
                verified_modalities=set(),
                created_at=now,
                updated_at=now,
            )
            self._profiles[profile.profile_id] = profile
            await asyncio.to_thread(self._write_payload)
            return profile

    async def update(
        self,
        profile_id: str,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: SecretStr | None | _UnsetApiKey,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        retries: int,
        input_modalities: set[Literal["text", "image"]] | None = None,
    ) -> ModelProfile:
        async with self._lock:
            current = self._get(profile_id)
            self._ensure_unique_name(name, excluding=profile_id)
            effective_key = (
                current.api_key if isinstance(api_key, _UnsetApiKey) else _clean_key(api_key)
            )
            updated = current.model_copy(
                update={
                    "name": name,
                    "base_url": base_url,
                    "model": model,
                    "api_key": effective_key,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout_seconds": timeout_seconds,
                    "retries": retries,
                    "input_modalities": input_modalities or current.input_modalities,
                    "verified_modalities": set(),
                    "last_verified_at": None,
                    "updated_at": datetime.now(UTC),
                }
            )
            self._profiles[profile_id] = updated
            await asyncio.to_thread(self._write_payload)
            return updated

    async def delete(self, profile_id: str) -> None:
        async with self._lock:
            self._get(profile_id)
            if profile_id == self._active_profile_id:
                raise StateConflictError(
                    "The active model profile cannot be deleted; activate another profile or Mock."
                )
            del self._profiles[profile_id]
            await asyncio.to_thread(self._write_payload)

    async def mark_verified(
        self,
        profile_id: str,
        modalities: set[Literal["text", "image"]],
    ) -> ModelProfile:
        async with self._lock:
            current = self._get(profile_id)
            if not modalities <= current.input_modalities:
                raise StateConflictError("Cannot verify modalities the profile does not declare")
            updated = current.model_copy(
                update={
                    "verified_modalities": modalities,
                    "last_verified_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            )
            self._profiles[profile_id] = updated
            await asyncio.to_thread(self._write_payload)
            return updated

    async def set_active(self, profile_id: str | None) -> ModelProfile | None:
        async with self._lock:
            profile = self._get(profile_id) if profile_id is not None else None
            self._active_profile_id = profile_id
            await asyncio.to_thread(self._write_payload)
            return profile

    def _get(self, profile_id: str) -> ModelProfile:
        profile = self._profiles.get(profile_id)
        if profile is None:
            raise NotFoundError(f"Model profile not found: {profile_id}")
        return profile

    def _ensure_unique_name(self, name: str, *, excluding: str | None = None) -> None:
        normalized = name.casefold()
        if any(
            profile.profile_id != excluding and profile.name.casefold() == normalized
            for profile in self._profiles.values()
        ):
            raise StateConflictError(f"Model profile name already exists: {name}")

    def _profile_from_settings(self) -> ModelProfile:
        now = datetime.now(UTC)
        return ModelProfile(
            profile_id=f"profile_{uuid4().hex}",
            name="现有环境配置",
            base_url=self._settings.model_base_url.rstrip("/"),
            model=self._settings.model_name,
            api_key=_clean_key(self._settings.model_api_key),
            temperature=self._settings.model_temperature,
            max_tokens=self._settings.model_max_tokens,
            timeout_seconds=self._settings.model_timeout_seconds,
            retries=self._settings.model_retries,
            input_modalities={"text"},
            verified_modalities=set(),
            created_at=now,
            updated_at=now,
        )

    def _has_environment_seed(self) -> bool:
        return (
            self._settings.model_provider in {"deepseek", "openai_compatible"}
            or self._settings.model_base_url != "https://api.openai.com/v1"
            or self._settings.model_name != "gpt-4.1-mini"
            or self._settings.model_api_key is not None
        )

    def _load_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("version") != 1:
            raise ValueError("Unsupported model profile file version")
        profiles: dict[str, ModelProfile] = {}
        for raw in payload.get("profiles", []):
            profile = ModelProfile.model_validate(raw)
            profiles[profile.profile_id] = profile
        active = payload.get("active_profile_id")
        if active is not None and active not in profiles:
            raise ValueError("Active model profile does not exist")
        self._profiles = profiles
        self._active_profile_id = active

    def _read_payload(self) -> dict[str, Any]:
        with self.path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Model profile file must contain an object")
        return payload

    def _write_payload(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "active_profile_id": self._active_profile_id,
            "profiles": [self._stored_profile(profile) for profile in self._profiles.values()],
        }
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            self.path.chmod(0o600)
            self._persisted_signature = self._path_signature()
        finally:
            temporary.unlink(missing_ok=True)

    def _path_signature(self) -> tuple[int, int, int, int] | None:
        try:
            metadata = self.path.stat()
        except FileNotFoundError:
            return None
        return (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
        )

    @staticmethod
    def _stored_profile(profile: ModelProfile) -> dict[str, Any]:
        payload = profile.model_dump(mode="json", exclude={"api_key"})
        payload["api_key"] = (
            profile.api_key.get_secret_value() if profile.api_key is not None else None
        )
        return payload


def _clean_key(api_key: SecretStr | None) -> SecretStr | None:
    if api_key is None:
        return None
    value = api_key.get_secret_value().strip()
    return SecretStr(value) if value else None
