"""Composition root for dependency injection."""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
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

    async def initialize_model(self) -> None:
        await self.model_profiles.initialize()
        if self.model_overridden:
            return
        active_id = self.model_profiles.active_profile_id
        profile = await self.model_profiles.get(active_id) if active_id is not None else None
        await self.model.activate(profile)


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
    registry = ToolRegistry(
        [
            *build_builtin_tools(),
            *build_workbench_tools(
                matlab_runner,
                paradigms,
                ica_resample_rate=settings.ica_resample_rate,
            ),
            ParseResultTableTool(),
        ]
    )
    skills = SkillRegistry.load(
        settings.skills_dir,
        known_tools={spec.name for spec in registry.specs()},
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
    )
