"""Composition root for dependency injection."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from eeg_agent.config import Settings
from eeg_agent.history import RunDeletionService
from eeg_agent.models import (
    ModelClient,
    ModelController,
    ModelProfileStore,
)
from eeg_agent.paradigms import ParadigmRegistry
from eeg_agent.permissions import PermissionManager
from eeg_agent.runtime import RunEngine, RunManager
from eeg_agent.skills import SkillRegistry
from eeg_agent.storage import Repository
from eeg_agent.tools import (
    MatlabRunner,
    ParseResultTableTool,
    ToolExecutor,
    ToolRegistry,
    build_builtin_tools,
    build_workbench_tools,
)
from eeg_agent.uploads import UploadService
from eeg_agent.workspace import WorkspaceManager
from rag.integration.client import RagClient, build_rag_client
from rag.integration.tools import build_rag_tools


@dataclass(slots=True)
class AppContainer:
    settings: Settings
    repository: Repository
    workspace: WorkspaceManager
    registry: ToolRegistry
    executor: ToolExecutor
    permissions: PermissionManager
    model: ModelController
    engine: RunEngine
    manager: RunManager
    uploads: UploadService
    skills: SkillRegistry
    history: RunDeletionService
    model_profiles: ModelProfileStore
    paradigms: ParadigmRegistry
    model_overridden: bool
    rag_client: RagClient | None
    rag_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    @property
    def rag_runtime_path(self) -> Path:
        return self.settings.data_dir / "runtime-settings.json"

    def is_rag_enabled(self) -> bool:
        return bool(
            self.settings.rag_enabled
            and self.rag_client is not None
            and self.registry.get("rag_retrieve") is not None
            and self.registry.get("verify_claim") is not None
        )

    async def initialize_rag(self) -> None:
        """Apply the persisted UI override, falling back to environment configuration."""

        enabled = bool(self.settings.rag_enabled)
        try:
            if self.rag_runtime_path.is_file():
                payload = json.loads(self.rag_runtime_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get("rag_enabled"), bool):
                    enabled = payload["rag_enabled"]
        except (OSError, ValueError):
            enabled = bool(self.settings.rag_enabled)
        await self.configure_rag(enabled, persist=False)

    async def configure_rag(self, enabled: bool, *, persist: bool = True) -> bool:
        """Atomically enable/disable RAG discovery, execution and client access at runtime."""

        async with self.rag_lock:
            if enabled:
                self.settings.rag_enabled = True
                if self.rag_client is None:
                    self.rag_client = build_rag_client(self.settings)
                if self.rag_client is None:
                    self.settings.rag_enabled = False
                    raise RuntimeError("Unable to initialize the configured RAG client.")
                for tool in build_rag_tools(
                    self.rag_client,
                    self.settings,
                    enabled=self.is_rag_enabled,
                ):
                    if self.registry.get(tool.spec.name) is None:
                        self.registry.register(tool)
            else:
                self.settings.rag_enabled = False
                self.registry.unregister("rag_retrieve")
                self.registry.unregister("verify_claim")
                client = self.rag_client
                self.rag_client = None
                if client is not None:
                    await client.close()

            if persist:
                await asyncio.to_thread(self._persist_rag_enabled, enabled)
            return self.is_rag_enabled()

    def _persist_rag_enabled(self, enabled: bool) -> None:
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        target = self.rag_runtime_path
        payload: dict[str, object] = {}
        try:
            if target.is_file():
                current = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(current, dict):
                    payload.update(current)
        except (OSError, ValueError):
            pass
        payload["rag_enabled"] = bool(enabled)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.chmod(temporary, 0o600)
        temporary.replace(target)

    async def initialize_model(self) -> None:
        await self.model_profiles.initialize()
        if self.model_overridden:
            return
        active_id = self.model_profiles.active_profile_id
        profile = await self.model_profiles.get(active_id) if active_id is not None else None
        await self.model.activate(profile)

    async def close_rag(self) -> None:
        if self.rag_client is not None:
            await self.rag_client.close()
            self.rag_client = None


def build_container(settings: Settings, model: ModelClient | None = None) -> AppContainer:
    repository = Repository(settings.database_path)
    workspace = WorkspaceManager(settings.runs_dir)
    clean_rawdata_root = settings.clean_rawdata_root
    if clean_rawdata_root is None and settings.eeglab_root is not None:
        discovered = settings.eeglab_root / "plugins" / "clean_rawdata"
        clean_rawdata_root = discovered if discovered.is_dir() else None
    matlab_runner = MatlabRunner(
        executable=settings.matlab_executable,
        eeglab_root=settings.eeglab_root,
        scripts_dir=settings.matlab_scripts_dir,
        clean_rawdata_root=clean_rawdata_root,
        timeout_seconds=settings.matlab_timeout_seconds,
    )
    paradigms = ParadigmRegistry(settings.paradigms_dir)
    rag_client = build_rag_client(settings)
    rag_tools = (
        build_rag_tools(rag_client, settings, enabled=lambda: bool(settings.rag_enabled))
        if rag_client is not None
        else []
    )
    registry = ToolRegistry(
        [
            *build_builtin_tools(),
            *build_workbench_tools(
                matlab_runner,
                paradigms,
                ica_resample_rate=settings.ica_resample_rate,
                rag_enabled=lambda: bool(settings.rag_enabled),
            ),
            ParseResultTableTool(),
            *rag_tools,
        ]
    )
    skills = SkillRegistry.load(
        settings.skills_dir,
        known_tools={spec.name for spec in registry.specs()},
        optional_missing_tool_skills={"literature-evidence"},
    )
    executor = ToolExecutor(registry)
    permissions = PermissionManager(repository)
    model_controller = ModelController.mock(model)
    model_profiles = ModelProfileStore(settings.model_profiles_path, settings)
    engine = RunEngine(
        repository=repository,
        workspace=workspace,
        registry=registry,
        executor=executor,
        permissions=permissions,
        model=model_controller,
        skills=skills,
        paradigms=paradigms,
        report_rag_query_limit=settings.rag_report_query_limit,
        rag_enabled=lambda: bool(settings.rag_enabled),
    )
    manager = RunManager(repository=repository, workspace=workspace, engine=engine)
    uploads = UploadService(
        repository=repository,
        workspace=workspace,
        max_file_bytes=settings.max_upload_bytes,
        max_run_bytes=settings.max_run_upload_bytes,
    )
    history = RunDeletionService(repository, workspace)
    return AppContainer(
        settings=settings,
        repository=repository,
        workspace=workspace,
        registry=registry,
        executor=executor,
        permissions=permissions,
        model=model_controller,
        engine=engine,
        manager=manager,
        uploads=uploads,
        skills=skills,
        history=history,
        model_profiles=model_profiles,
        paradigms=paradigms,
        model_overridden=model is not None,
        rag_client=rag_client,
    )
