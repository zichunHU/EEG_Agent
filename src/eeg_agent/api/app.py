"""Local single-user FastAPI surface for the autonomous harness."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from eeg_agent.config import Settings, get_settings
from eeg_agent.domain import (
    CapabilityAvailability,
    CapabilityStatus,
    PermissionLevel,
    RunStatus,
)
from eeg_agent.models import ModelClient
from eeg_agent.storage import NotFoundError, StateConflictError
from eeg_agent.tools.matlab import clean_rawdata_root_is_supported
from eeg_agent.uploads import UploadLimitError
from eeg_agent.workspace import WorkspaceError

from .container import AppContainer, build_container
from .schemas import (
    AcceptedResponse,
    ContinueRequest,
    HealthResponse,
    PermissionDecisionRequest,
    RunCreateRequest,
    RunDetail,
    RuntimeModelUpdate,
    UploadResponse,
    UserInputAnswer,
)


def create_app(settings: Settings | None = None, model: ModelClient | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    container = build_container(resolved_settings, model)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        del app
        resolved_settings.data_dir.mkdir(parents=True, exist_ok=True)
        await container.repository.initialize()
        await container.repository.mark_active_runs_interrupted()
        try:
            yield
        finally:
            await container.manager.shutdown()

    app = FastAPI(
        title="EEG Agent Harness",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.container = container
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.parsed_cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    _install_exception_handlers(app)
    _install_routes(app, container)
    if resolved_settings.frontend_dist.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=resolved_settings.frontend_dist, html=True),
            name="frontend",
        )
    return app


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
        del request
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(StateConflictError)
    async def conflict_handler(request: Request, exc: StateConflictError) -> JSONResponse:
        del request
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(WorkspaceError)
    async def workspace_handler(request: Request, exc: WorkspaceError) -> JSONResponse:
        del request
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(UploadLimitError)
    async def upload_limit_handler(request: Request, exc: UploadLimitError) -> JSONResponse:
        del request
        return JSONResponse(status_code=413, content={"detail": str(exc)})


def _install_routes(app: FastAPI, container: AppContainer) -> None:
    def matlab_inspection_configured() -> bool:
        settings = container.settings
        return bool(
            settings.matlab_executable.is_file()
            and settings.eeglab_root
            and (settings.eeglab_root / "eeglab.m").is_file()
            and (settings.matlab_scripts_dir / "eeg_agent_inspect_from_env.m").is_file()
        )

    def matlab_preprocessing_configured() -> bool:
        settings = container.settings
        return bool(
            matlab_inspection_configured()
            and clean_rawdata_root_is_supported(settings.clean_rawdata_root)
            and (
                settings.matlab_scripts_dir / "eeg_agent_preprocess_continuous_from_env.m"
            ).is_file()
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        schema_version = await container.repository.schema_version()
        model_status = container.model.status
        return HealthResponse(
            status="ok",
            database_schema=schema_version,
            model_provider=model_status.provider,
            model_configured=model_status.configured,
        )

    @app.post("/api/runs", response_model=RunDetail, status_code=status.HTTP_201_CREATED)
    async def create_run(request: RunCreateRequest) -> RunDetail:
        known_tools = {spec.name: spec for spec in container.registry.specs()}
        unknown = request.auto_allow_tools - known_tools.keys()
        if unknown:
            raise HTTPException(422, detail=f"Unknown tools in auto_allow_tools: {sorted(unknown)}")
        invalid = {
            name
            for name in request.auto_allow_tools
            if known_tools[name].permission_level
            not in {PermissionLevel.CONFIGURABLE, PermissionLevel.CONFIRM}
        }
        if invalid:
            raise HTTPException(
                422,
                detail=f"Only configurable or confirm tools can be auto-allowed: {sorted(invalid)}",
            )
        run = await container.repository.create_run(
            request.to_goal(),
            max_turns=request.max_turns,
            auto_allow_tools=request.auto_allow_tools,
        )
        container.workspace.ensure_run(run.run_id)
        return await _run_detail(container, run.run_id)

    @app.get("/api/runs")
    async def list_runs() -> list[dict[str, object]]:
        return [run.model_dump(mode="json") for run in await container.repository.list_runs()]

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    async def get_run(run_id: str) -> RunDetail:
        return await _run_detail(container, run_id)

    @app.post("/api/runs/{run_id}/uploads", response_model=UploadResponse)
    async def upload_files(
        run_id: str,
        files: Annotated[list[UploadFile], File(description="One or more run materials")],
    ) -> UploadResponse:
        if not files:
            raise HTTPException(422, detail="At least one file is required")
        uploaded = []
        for upload in files:
            try:
                uploaded.append(await container.uploads.save(run_id, upload))
            finally:
                await upload.close()
        return UploadResponse(files=uploaded)

    @app.post(
        "/api/runs/{run_id}/continue",
        response_model=AcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def continue_run(run_id: str, request: ContinueRequest) -> AcceptedResponse:
        await container.manager.start(run_id, max_steps=request.max_steps)
        return AcceptedResponse(run_id=run_id)

    @app.post(
        "/api/runs/{run_id}/input",
        response_model=AcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def answer_input(run_id: str, request: UserInputAnswer) -> AcceptedResponse:
        pending = await container.repository.get_user_request(request.request_id)
        if pending.run_id != run_id:
            raise NotFoundError(f"User input request not found in run: {request.request_id}")
        await container.manager.answer_user_input(request.request_id, request.answer)
        return AcceptedResponse(run_id=run_id)

    @app.post("/api/runs/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
    async def cancel_run(run_id: str) -> AcceptedResponse:
        await container.manager.cancel(run_id)
        return AcceptedResponse(run_id=run_id, status=RunStatus.CANCELLED)

    @app.post(
        "/api/permissions/{request_id}",
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def decide_permission(
        request_id: str,
        request: PermissionDecisionRequest,
    ) -> AcceptedResponse:
        decided = await container.manager.decide_permission(
            request_id,
            decision=request.decision,
            scope=request.scope,
            feedback=request.feedback,
        )
        return AcceptedResponse(run_id=decided.run_id)

    @app.get("/api/tools")
    async def list_tools() -> list[dict[str, object]]:
        return [spec.model_dump(mode="json") for spec in container.registry.specs()]

    @app.get("/api/tools/{tool_name}")
    async def get_tool(tool_name: str) -> dict[str, object]:
        tool = container.registry.get(tool_name)
        if tool is None:
            raise NotFoundError(f"Tool not found: {tool_name}")
        return tool.spec.model_dump(mode="json")

    @app.get("/api/skills")
    async def list_skills() -> list[dict[str, object]]:
        return [spec.model_dump(mode="json") for spec in container.skills.specs()]

    @app.get("/api/skills/{skill_name}")
    async def get_skill(skill_name: str) -> dict[str, object]:
        try:
            skill = container.skills.activate(skill_name)
        except KeyError as exc:
            raise NotFoundError(f"Skill not found: {skill_name}") from exc
        return {
            "name": skill.name,
            "description": skill.description,
            "allowed_tools": skill.allowed_tools,
        }

    @app.get("/api/capabilities")
    async def list_capabilities() -> list[CapabilityStatus]:
        matlab_status = (
            CapabilityAvailability.AVAILABLE
            if matlab_inspection_configured()
            else CapabilityAvailability.UNCONFIGURED
        )
        preprocessing_status = (
            CapabilityAvailability.AVAILABLE
            if matlab_preprocessing_configured()
            else CapabilityAvailability.UNCONFIGURED
        )
        available = [
            CapabilityStatus(
                name="web_harness",
                status=CapabilityAvailability.AVAILABLE,
                detail="Persistent runs, permissions, SSE events, and artifacts are enabled.",
            ),
            CapabilityStatus(
                name="result_table_analysis",
                status=CapabilityAvailability.AVAILABLE,
                detail="CSV, TSV, XLSX, and JSON evidence parsing is enabled.",
            ),
            CapabilityStatus(
                name="matlab_eeglab_inspection",
                status=matlab_status,
                detail=(
                    "Audited SET and BrainVision inspection is ready."
                    if matlab_inspection_configured()
                    else "Configure MATLAB executable and EEGLAB root."
                ),
            ),
            CapabilityStatus(
                name="matlab_eeglab_continuous_preprocessing",
                status=preprocessing_status,
                detail=(
                    "Audited continuous preprocessing with Clean Rawdata is ready."
                    if matlab_preprocessing_configured()
                    else (
                        "Configure MATLAB, EEGLAB, Clean Rawdata, and the audited "
                        "continuous-preprocessing entrypoint."
                    )
                ),
            ),
        ]
        deferred = [
            CapabilityStatus(
                name=name,
                status=CapabilityAvailability.UNAVAILABLE,
                detail="Deferred by the v0.1 harness scope.",
            )
            for name in ("rag", "vision_analysis", "model_fine_tuning", "pdf_export")
        ]
        return [*available, *deferred]

    @app.get("/api/system/model")
    async def model_status() -> dict[str, object]:
        return container.model.status.model_dump()

    @app.put("/api/system/model")
    async def configure_model(request: RuntimeModelUpdate) -> dict[str, object]:
        configured = await container.model.configure_openai_compatible(
            base_url=request.base_url,
            api_key=request.api_key,
            model=request.model,
            timeout_seconds=request.timeout_seconds,
            retries=request.retries,
        )
        return configured.model_dump()

    @app.post("/api/system/model/reset")
    async def reset_model() -> dict[str, object]:
        return (await container.model.reset()).model_dump()

    @app.get("/api/system/matlab")
    async def matlab_status() -> dict[str, object]:
        settings = container.settings
        return {
            "configured": matlab_inspection_configured(),
            "preprocessing_configured": matlab_preprocessing_configured(),
            "executable": str(settings.matlab_executable),
            "eeglab_root": str(settings.eeglab_root) if settings.eeglab_root else None,
            "clean_rawdata_root": (
                str(settings.clean_rawdata_root) if settings.clean_rawdata_root else None
            ),
            "scripts_dir": str(settings.matlab_scripts_dir),
        }

    @app.get("/api/runs/{run_id}/artifacts")
    async def list_artifacts(run_id: str) -> list[dict[str, object]]:
        await container.repository.get_run(run_id)
        return [
            artifact.model_dump(mode="json")
            for artifact in await container.repository.list_artifacts(run_id)
        ]

    @app.get("/api/runs/{run_id}/artifacts/{artifact_id}", response_class=FileResponse)
    async def download_artifact(run_id: str, artifact_id: str) -> FileResponse:
        artifact = await container.repository.get_artifact(artifact_id)
        if artifact.run_id != run_id:
            raise NotFoundError(f"Artifact not found in run: {artifact_id}")
        path = container.workspace.resolve_relative(run_id, artifact.relative_path)
        if not path.is_file() or path.is_symlink():
            raise NotFoundError(f"Artifact file is missing: {artifact_id}")
        return FileResponse(path, filename=path.name)

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(
        run_id: str,
        request: Request,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        after: Annotated[int, Query(ge=0)] = 0,
        follow: bool = True,
    ) -> StreamingResponse:
        await container.repository.get_run(run_id)
        cursor = after
        if last_event_id:
            try:
                cursor = max(cursor, int(last_event_id))
            except ValueError as exc:
                raise HTTPException(400, detail="Last-Event-ID must be an integer") from exc

        async def event_source() -> AsyncIterator[str]:
            current = cursor
            heartbeat_at = time.monotonic()
            while True:
                events = await container.repository.list_events(run_id, after_event_id=current)
                for event in events:
                    current = event.event_id
                    data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                    yield f"id: {event.event_id}\nevent: {event.event_type}\ndata: {data}\n\n"
                if not follow:
                    return
                if await request.is_disconnected():
                    return
                now = time.monotonic()
                if now - heartbeat_at >= container.settings.sse_heartbeat_seconds:
                    yield ": keep-alive\n\n"
                    heartbeat_at = now
                await asyncio.sleep(container.settings.sse_poll_seconds)

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


async def _run_detail(container: AppContainer, run_id: str) -> RunDetail:
    return RunDetail(
        run=await container.repository.get_run(run_id),
        pending_permission=await container.repository.get_pending_permission(run_id),
        pending_user_input=await container.repository.get_pending_user_request(run_id),
        files=await container.repository.list_uploaded_files(run_id),
        artifacts=await container.repository.list_artifacts(run_id),
        active_skills=await container.repository.list_active_skills(run_id),
        steps=await container.repository.list_steps(run_id),
    )


app = create_app()
