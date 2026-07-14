"""Composition root for dependency injection."""

from __future__ import annotations

from dataclasses import dataclass

from eeg_agent.config import Settings
from eeg_agent.models import (
    ModelClient,
    ModelController,
    OpenAICompatibleModelClient,
    RuntimeModelStatus,
)
from eeg_agent.permissions import PermissionManager
from eeg_agent.runtime import RunEngine, RunManager
from eeg_agent.skills import SkillRegistry
from eeg_agent.storage import Repository
from eeg_agent.tools import (
    InspectEegDatasetTool,
    MatlabRunner,
    ParseResultTableTool,
    PreprocessContinuousEegTool,
    ToolExecutor,
    ToolRegistry,
    build_builtin_tools,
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


def build_container(settings: Settings, model: ModelClient | None = None) -> AppContainer:
    repository = Repository(settings.database_path)
    workspace = WorkspaceManager(settings.runs_dir)
    matlab_runner = MatlabRunner(
        executable=settings.matlab_executable,
        eeglab_root=settings.eeglab_root,
        scripts_dir=settings.matlab_scripts_dir,
        clean_rawdata_root=settings.clean_rawdata_root,
        timeout_seconds=settings.matlab_timeout_seconds,
    )
    registry = ToolRegistry(
        [
            *build_builtin_tools(),
            ParseResultTableTool(),
            InspectEegDatasetTool(matlab_runner),
            PreprocessContinuousEegTool(matlab_runner),
        ]
    )
    skills = SkillRegistry.load(
        settings.skills_dir,
        known_tools={spec.name for spec in registry.specs()},
    )
    executor = ToolExecutor(registry)
    permissions = PermissionManager(repository)
    model_controller = _build_model_controller(settings, model)
    engine = RunEngine(
        repository=repository,
        workspace=workspace,
        registry=registry,
        executor=executor,
        permissions=permissions,
        model=model_controller,
        skills=skills,
    )
    manager = RunManager(repository=repository, workspace=workspace, engine=engine)
    uploads = UploadService(
        repository=repository,
        workspace=workspace,
        max_file_bytes=settings.max_upload_bytes,
        max_run_bytes=settings.max_run_upload_bytes,
    )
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
    )


def _build_model_controller(settings: Settings, model: ModelClient | None) -> ModelController:
    if model is not None:
        return ModelController.mock(model)
    if settings.model_provider == "openai_compatible":
        client = OpenAICompatibleModelClient(
            base_url=settings.model_base_url,
            api_key=settings.model_api_key,
            model=settings.model_name,
            timeout_seconds=settings.model_timeout_seconds,
            retries=settings.model_retries,
        )
        return ModelController(
            client,
            RuntimeModelStatus(
                provider="openai_compatible",
                model=settings.model_name,
                base_url=settings.model_base_url,
                configured=True,
                has_api_key=settings.model_api_key is not None,
            ),
        )
    return ModelController.mock()
