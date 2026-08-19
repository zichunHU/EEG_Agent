"""Local single-user FastAPI surface for the autonomous harness."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

from eeg_agent.config import Settings, get_settings
from eeg_agent.domain import (
    CapabilityAvailability,
    CapabilityStatus,
    EventType,
    PermissionLevel,
    ReviewDecisionInput,
    ReviewRequest,
    ReviewStatus,
    RunStatus,
    UploadedFile,
    VisionConsent,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.eeg import EegParseError, read_eeg_info, read_eeg_window
from eeg_agent.models import (
    UNSET_API_KEY,
    ModelClient,
    ModelClientError,
    OpenAICompatibleModelClient,
)
from eeg_agent.paradigms import ParadigmConfig
from eeg_agent.storage import NotFoundError, StateConflictError
from eeg_agent.tools.matlab import clean_rawdata_root_is_supported
from eeg_agent.uploads import UploadLimitError
from eeg_agent.workspace import WorkspaceError
from rag.integration.client import RagClientError

from .container import AppContainer, build_container
from .schemas import (
    AcceptedResponse,
    ContinueRequest,
    EegInfoResponse,
    EegRawResponse,
    HealthResponse,
    ModelConnectionTestResponse,
    ModelListResponse,
    ModelProfileActivation,
    ModelProfileCatalog,
    ModelProfilePublic,
    ModelProfileWrite,
    PermissionDecisionRequest,
    RagFeatureToggleRequest,
    RagRetrieveProbeRequest,
    RagRetrieveProbeResponse,
    ReviewDecisionRequest,
    RunCreateRequest,
    RunDeleteRequest,
    RunDeleteResponse,
    RunDetail,
    UploadResponse,
    UserInputAnswer,
    VisionConsentRequest,
    VisualSelectionRequest,
)


class SpaStaticFiles(StaticFiles):
    """Serve the React entry point for client-side routes without masking API 404s."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        normalized = path.replace("\\", "/").lstrip("/")
        is_client_route = not normalized.startswith("api/") and "." not in Path(normalized).name
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or not is_client_route:
                raise
            return await super().get_response("index.html", scope)
        if response.status_code == 404 and is_client_route:
            return await super().get_response("index.html", scope)
        return response


def create_app(settings: Settings | None = None, model: ModelClient | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    container = build_container(resolved_settings, model)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        del app
        resolved_settings.data_dir.mkdir(parents=True, exist_ok=True)
        await container.repository.initialize()
        await container.history.recover_staged_deletions()
        await container.repository.mark_active_runs_interrupted()
        await container.initialize_rag()
        await container.initialize_model()
        try:
            yield
        finally:
            await container.manager.shutdown()
            await container.close_rag()

    app = FastAPI(
        title="EEG Agent Harness + Conditional RAG",
        version="0.2.0",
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
            SpaStaticFiles(directory=resolved_settings.frontend_dist, html=True),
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

    @app.exception_handler(EegParseError)
    async def eeg_parse_handler(request: Request, exc: EegParseError) -> JSONResponse:
        del request
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ModelClientError)
    async def model_client_handler(request: Request, exc: ModelClientError) -> JSONResponse:
        del request
        return JSONResponse(status_code=502, content={"detail": str(exc)})


def _install_routes(app: FastAPI, container: AppContainer) -> None:
    async def model_catalog() -> ModelProfileCatalog:
        changed = await container.model_profiles.reload_if_changed()
        if changed and not container.model_overridden:

            async def activate_reloaded_profile() -> None:
                active_id = container.model_profiles.active_profile_id
                profile = (
                    await container.model_profiles.get(active_id) if active_id is not None else None
                )
                await container.model.activate(profile)

            await container.manager.apply_model_change(activate_reloaded_profile)
        profiles = await container.model_profiles.list_profiles()
        active_id = container.model_profiles.active_profile_id
        return ModelProfileCatalog(
            active_profile_id=active_id,
            runtime=container.model.status.model_dump(),
            profiles=[
                ModelProfilePublic.model_validate(profile.public_dict(active_profile_id=active_id))
                for profile in profiles
            ],
        )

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

    @app.get("/api/paradigms", response_model=list[ParadigmConfig])
    async def list_paradigms() -> list[ParadigmConfig]:
        return container.paradigms.list()

    @app.post("/api/runs", response_model=RunDetail, status_code=status.HTTP_201_CREATED)
    async def create_run(request: RunCreateRequest) -> RunDetail:
        if request.constraints.paradigm_id == "unconfigured":
            raise HTTPException(422, detail="需要选择实验范式（paradigm_id）")
        try:
            container.paradigms.get(request.constraints.paradigm_id)
        except KeyError as exc:
            raise HTTPException(422, detail=str(exc)) from exc

        # RAG readiness is intentionally not a Run-start gate.  The report-phase
        # mandatory retrieval attempt records a not-ready/failure reason and the
        # analysis/report pipeline continues.  /api/rag/status remains available
        # for proactive diagnostics without making RAG availability a success gate.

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

    @app.post("/api/runs/delete", response_model=RunDeleteResponse)
    async def delete_runs(request: RunDeleteRequest) -> RunDeleteResponse:
        result = await container.manager.delete_runs(
            container.history,
            None if request.mode == "all" else request.run_ids,
        )
        return RunDeleteResponse(
            deleted_run_ids=result.deleted_run_ids,
            deleted_count=result.deleted_count,
            reclaimed_bytes=result.reclaimed_bytes,
            warnings=result.warnings,
        )

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    async def get_run(run_id: str) -> RunDetail:
        return await _run_detail(container, run_id)

    @app.get(
        "/api/runs/{run_id}/reviews/pending",
        response_model=list[ReviewRequest],
    )
    async def pending_reviews(run_id: str) -> list[ReviewRequest]:
        await container.repository.get_run(run_id)
        return await container.repository.list_reviews(run_id, status=ReviewStatus.PENDING)

    @app.post(
        "/api/runs/{run_id}/reviews/{review_id}",
        response_model=ReviewRequest,
    )
    async def decide_review(
        run_id: str,
        review_id: str,
        request: ReviewDecisionRequest,
    ) -> ReviewRequest:
        review = await container.repository.get_review(review_id)
        if review.run_id != run_id:
            raise NotFoundError(f"Review not found in run: {review_id}")
        return await container.manager.decide_review(
            review_id,
            ReviewDecisionInput.model_validate(request),
        )

    @app.post(
        "/api/runs/{run_id}/visual-evidence/select",
        response_model=list[VisualEvidenceRef],
    )
    async def select_visual_evidence(
        run_id: str, request: VisualSelectionRequest
    ) -> list[VisualEvidenceRef]:
        await container.repository.get_run(run_id)
        return await container.repository.select_visual_evidence(run_id, request.visual_ids)

    @app.post(
        "/api/runs/{run_id}/vision-consent",
        response_model=VisionConsent,
    )
    async def grant_vision_consent(run_id: str, request: VisionConsentRequest) -> VisionConsent:
        await container.repository.get_run(run_id)
        return await container.repository.grant_vision_consent(
            VisionConsent(
                run_id=run_id,
                profile_id=request.profile_id,
                source_kinds=request.source_kinds,
                granted_at=utc_now(),
            )
        )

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

    @app.get("/api/eeg/info", response_model=EegInfoResponse)
    async def eeg_info(
        run_id: Annotated[str, Query(min_length=5)],
        file_id: Annotated[str, Query(min_length=6)],
    ) -> EegInfoResponse:
        uploaded, path = await _resolve_eeg_upload(container, run_id, file_id)
        fallback_metadata = await _inspection_metadata(container, run_id, uploaded)
        info = await run_in_threadpool(read_eeg_info, path, fallback_metadata)
        return EegInfoResponse(
            run_id=run_id,
            file_id=file_id,
            file_name=uploaded.original_name,
            channel_names=info.channel_names,
            channel_types=info.channel_types,
            channel_units=info.channel_units,
            channel_count=info.channel_count,
            eeg_channel_count=info.eeg_channel_count,
            auxiliary_channel_count=info.auxiliary_channel_count,
            sampling_rate=info.sampling_rate,
            duration=info.duration,
            sample_count=info.sample_count,
        )

    @app.get("/api/eeg/raw", response_model=EegRawResponse)
    async def eeg_raw(
        run_id: Annotated[str, Query(min_length=5)],
        file_id: Annotated[str, Query(min_length=6)],
        start: Annotated[float, Query(ge=0)] = 0.0,
        end: Annotated[float, Query(gt=0)] = 10.0,
        channels: Annotated[list[str] | None, Query()] = None,
    ) -> EegRawResponse:
        if end <= start:
            raise HTTPException(422, detail="end must be greater than start")
        if end - start > container.settings.eeg_max_window_seconds:
            raise HTTPException(
                422,
                detail=(
                    "Requested EEG window exceeds the configured maximum of "
                    f"{container.settings.eeg_max_window_seconds:g} seconds"
                ),
            )
        uploaded, path = await _resolve_eeg_upload(container, run_id, file_id)
        fallback_metadata = await _inspection_metadata(container, run_id, uploaded)
        info = await run_in_threadpool(read_eeg_info, path, fallback_metadata)
        selected_count = len(channels) if channels else info.channel_count
        estimated_samples = int((end - start) * info.sampling_rate) + 1
        if selected_count * estimated_samples > container.settings.eeg_max_response_values:
            raise HTTPException(
                413,
                detail=(
                    "Requested EEG window contains too many values; select fewer channels or time"
                ),
            )
        window = await run_in_threadpool(
            read_eeg_window,
            path,
            start=start,
            end=end,
            channels=channels,
            fallback_metadata=fallback_metadata,
        )
        return EegRawResponse(
            run_id=run_id,
            file_id=file_id,
            channel_names=window.channel_names,
            channel_types=window.channel_types,
            channel_units=window.channel_units,
            sampling_rate=window.sampling_rate,
            start=window.start,
            end=window.end,
            sample_count=window.data.shape[1],
            data=window.json_data(),
        )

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
        # Keep the public EEG workbench discovery surface stable. RAG tools are
        # execution capabilities activated by evidence mode, not part of the
        # base interactive tool catalogue.
        hidden = {"rag_retrieve", "verify_claim"}
        return [
            spec.model_dump(mode="json")
            for spec in container.registry.specs()
            if spec.name not in hidden
        ]

    @app.get("/api/tools/{tool_name}")
    async def get_tool(tool_name: str) -> dict[str, object]:
        tool = container.registry.get(tool_name)
        if tool is None:
            raise NotFoundError(f"Tool not found: {tool_name}")
        return tool.spec.model_dump(mode="json")

    @app.get("/api/skills")
    async def list_skills() -> list[dict[str, object]]:
        return [
            spec.model_dump(mode="json")
            for spec in container.skills.specs()
            if container.is_rag_enabled() or spec.name != "literature-evidence"
        ]

    @app.get("/api/skills/{skill_name}")
    async def get_skill(skill_name: str) -> dict[str, object]:
        if skill_name == "literature-evidence" and not container.is_rag_enabled():
            raise NotFoundError("Skill not found: literature-evidence")
        try:
            skill = container.skills.activate(skill_name)
        except KeyError as exc:
            raise NotFoundError(f"Skill not found: {skill_name}") from exc
        return {
            "name": skill.name,
            "description": skill.description,
            "allowed_tools": skill.allowed_tools,
            "instructions": skill.instructions,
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
            CapabilityStatus(
                name="event_related_potential_analysis",
                status=CapabilityAvailability.AVAILABLE,
                detail=(
                    "Event detection, epoching, baseline correction, ERP averaging, "
                    "descriptive peak detection, and traceable ERP artifacts are enabled."
                ),
            ),
            CapabilityStatus(
                name="vision_analysis",
                status=(
                    CapabilityAvailability.AVAILABLE
                    if "image" in container.model.status.verified_input_modalities
                    else CapabilityAvailability.UNCONFIGURED
                ),
                detail=(
                    "The active profile passed a real image test; "
                    "run-local consent is still required."
                    if "image" in container.model.status.verified_input_modalities
                    else "Enable image input and pass the profile's real vision connection test."
                ),
            ),
        ]
        rag_ready = False
        rag_detail = "RAG is disabled by the runtime feature switch."
        if container.is_rag_enabled() and container.rag_client is not None:
            try:
                rag_preflight = await container.rag_client.status()
                rag_ready = bool(rag_preflight.get("ready"))
                if rag_ready:
                    rag_detail = (
                        "Conditional read-only RAG tools are enabled via "
                        f"{container.settings.rag_transport}."
                    )
                else:
                    rag_detail = "RAG client exists but the evidence service is not ready."
            except Exception:
                rag_detail = "RAG client exists but the evidence service is unavailable."
        rag_status = (
            CapabilityAvailability.AVAILABLE if rag_ready else CapabilityAvailability.UNAVAILABLE
        )
        optional = [
            CapabilityStatus(name="rag", status=rag_status, detail=rag_detail),
            CapabilityStatus(
                name="model_fine_tuning",
                status=CapabilityAvailability.UNAVAILABLE,
                detail="Deferred by the v0.1 harness scope.",
            ),
            CapabilityStatus(
                name="pdf_export",
                status=CapabilityAvailability.UNAVAILABLE,
                detail="Deferred by the v0.1 harness scope.",
            ),
        ]
        return [*available, *optional]

    async def current_rag_status() -> dict[str, object]:
        if not container.is_rag_enabled() or container.rag_client is None:
            return {
                "enabled": False,
                "transport": container.settings.rag_transport,
                "ready": False,
                "detail": "RAG is disabled in Harness settings.",
            }
        try:
            status_payload = await container.rag_client.status()
        except RuntimeError as exc:
            return {
                "enabled": True,
                "transport": container.settings.rag_transport,
                "ready": False,
                "detail": str(exc),
            }
        return {
            "enabled": True,
            "transport": container.settings.rag_transport,
            **status_payload,
        }

    @app.get("/api/rag/status")
    async def rag_status() -> dict[str, object]:
        return await current_rag_status()

    @app.put("/api/rag/settings")
    async def update_rag_settings(request: RagFeatureToggleRequest) -> dict[str, object]:
        try:
            await container.configure_rag(request.enabled)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return await current_rag_status()

    @app.post("/api/rag/test-retrieve", response_model=RagRetrieveProbeResponse)
    async def rag_test_retrieve(
        request: RagRetrieveProbeRequest,
    ) -> RagRetrieveProbeResponse:
        """Exercise the exact configured RAG client used by ``rag_retrieve``.

        The endpoint is diagnostics-only and read-only. In HTTP mode it tests
        Agent -> sidecar authentication, /v1/retrieve and EvidenceBundle contract
        validation. In local mode it tests LocalRagClient -> RagService directly.
        """

        settings = container.settings
        upstream = (
            f"{settings.rag_api_base_url.rstrip('/')}/v1/retrieve"
            if settings.rag_transport == "http"
            else "local://RagService.retrieve"
        )
        if not container.is_rag_enabled() or container.rag_client is None:
            return RagRetrieveProbeResponse(
                ok=False,
                reachable=False,
                enabled=False,
                transport=settings.rag_transport,
                upstream=upstream,
                latency_ms=0,
                detail="RAG is disabled in Harness settings.",
            )

        operation_id = f"probe:{uuid4().hex}"
        started = time.perf_counter()
        try:
            bundle = await container.rag_client.retrieve(
                query=request.query,
                top_k=min(request.top_k, settings.rag_max_top_k),
                filters=(
                    request.filters.model_dump(mode="json") if request.filters is not None else None
                ),
                run_context=(
                    request.run_context.model_dump(mode="json")
                    if request.run_context is not None
                    else None
                ),
                operation_id=operation_id,
                retrieval_strategy=request.retrieval_strategy,
            )
        except RagClientError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000)
            reachable = settings.rag_transport == "local" or exc.status_code is not None
            return RagRetrieveProbeResponse(
                ok=False,
                reachable=reachable,
                enabled=True,
                transport=settings.rag_transport,
                upstream=upstream,
                operation_id=operation_id,
                latency_ms=latency_ms,
                detail=str(exc)[:1_000],
                error_code=exc.code,
                http_status=exc.status_code,
                retryable=exc.retryable,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000)
            return RagRetrieveProbeResponse(
                ok=False,
                reachable=settings.rag_transport == "local",
                enabled=True,
                transport=settings.rag_transport,
                upstream=upstream,
                operation_id=operation_id,
                latency_ms=latency_ms,
                detail=f"RAG diagnostic retrieve failed: {type(exc).__name__}: {exc}"[:1_000],
            )

        latency_ms = round((time.perf_counter() - started) * 1000)
        raw_warnings = bundle.get("warnings", [])
        warnings = (
            [str(item)[:1_000] for item in raw_warnings] if isinstance(raw_warnings, list) else []
        )
        passages = bundle.get("passages", [])
        citations = bundle.get("citations", [])
        retrieve_status = bundle.get("status")
        return RagRetrieveProbeResponse(
            ok=True,
            reachable=True,
            enabled=True,
            transport=settings.rag_transport,
            upstream=upstream,
            operation_id=operation_id,
            latency_ms=latency_ms,
            retrieve_status=retrieve_status,
            passage_count=len(passages) if isinstance(passages, list) else 0,
            citation_count=len(citations) if isinstance(citations, list) else 0,
            warnings=warnings,
            detail=(
                "RAG retrieve round-trip succeeded and the response contract was accepted."
                if retrieve_status != "not_ready"
                else "RAG endpoint is reachable, but the evidence service reported not_ready."
            ),
            bundle=bundle if request.include_bundle else None,
        )

    @app.get("/api/runs/{run_id}/model-usage")
    async def model_usage(run_id: str) -> list[dict[str, object]]:
        """Development-facing proof of provider/model calls for one persisted run."""

        await container.repository.get_run(run_id)
        return [
            event.model_dump(mode="json")
            for event in await container.repository.list_events(run_id)
            if event.event_type is EventType.MODEL_INVOKED
        ]

    @app.get("/api/model-profiles", response_model=ModelProfileCatalog)
    async def list_model_profiles() -> ModelProfileCatalog:
        return await model_catalog()

    @app.post(
        "/api/model-profiles",
        response_model=ModelProfilePublic,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_model_profile(request: ModelProfileWrite) -> ModelProfilePublic:
        profile = await container.model_profiles.create(
            name=request.name,
            base_url=request.base_url,
            model=request.model,
            api_key=request.api_key,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            timeout_seconds=request.timeout_seconds,
            retries=request.retries,
            input_modalities=request.input_modalities,
        )
        return ModelProfilePublic.model_validate(
            profile.public_dict(active_profile_id=container.model_profiles.active_profile_id)
        )

    @app.put("/api/model-profiles/active", response_model=ModelProfileCatalog)
    async def activate_model_profile(request: ModelProfileActivation) -> ModelProfileCatalog:
        if request.profile_id == container.model_profiles.active_profile_id:
            return await model_catalog()

        async def activate() -> ModelProfileCatalog:
            profile = await container.model_profiles.set_active(request.profile_id)
            await container.model.activate(profile)
            return await model_catalog()

        return await container.manager.apply_model_change(activate)

    @app.put("/api/model-profiles/{profile_id}", response_model=ModelProfilePublic)
    async def update_model_profile(
        profile_id: str,
        request: ModelProfileWrite,
    ) -> ModelProfilePublic:
        api_key = request.api_key if "api_key" in request.model_fields_set else UNSET_API_KEY

        async def update() -> ModelProfilePublic:
            profile = await container.model_profiles.update(
                profile_id,
                name=request.name,
                base_url=request.base_url,
                model=request.model,
                api_key=api_key,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout_seconds=request.timeout_seconds,
                retries=request.retries,
                input_modalities=request.input_modalities,
            )
            if profile_id == container.model_profiles.active_profile_id:
                await container.model.activate(profile)
            return ModelProfilePublic.model_validate(
                profile.public_dict(active_profile_id=container.model_profiles.active_profile_id)
            )

        if profile_id == container.model_profiles.active_profile_id:
            return await container.manager.apply_model_change(update)
        return await update()

    @app.delete("/api/model-profiles/{profile_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_model_profile(profile_id: str) -> Response:
        await container.model_profiles.delete(profile_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post(
        "/api/model-profiles/{profile_id}/test",
        response_model=ModelConnectionTestResponse,
    )
    async def test_model_profile(profile_id: str) -> ModelConnectionTestResponse:
        profile = await container.model_profiles.get(profile_id)
        client = OpenAICompatibleModelClient(
            base_url=profile.base_url,
            api_key=profile.api_key,
            model=profile.model,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            timeout_seconds=profile.timeout_seconds,
            retries=profile.retries,
        )
        try:
            result = await client.test_connection(
                require_vision="image" in profile.input_modalities
            )
        finally:
            await client.close()
        verified = set(result.tested_modalities)

        async def persist_verification() -> None:
            updated = await container.model_profiles.mark_verified(profile_id, verified)
            if profile_id == container.model_profiles.active_profile_id:
                await container.model.activate(updated)

        if profile_id == container.model_profiles.active_profile_id:
            await container.manager.apply_model_change(persist_verification)
        else:
            await persist_verification()
        return ModelConnectionTestResponse(
            model=result.model,
            latency_ms=result.latency_ms,
            token_parameter=result.token_parameter,
            tested_modalities=list(result.tested_modalities),
            vision_verified=result.vision_verified,
        )

    @app.get("/api/model-profiles/{profile_id}/models", response_model=ModelListResponse)
    async def list_profile_models(profile_id: str) -> ModelListResponse:
        profile = await container.model_profiles.get(profile_id)
        client = OpenAICompatibleModelClient(
            base_url=profile.base_url,
            api_key=profile.api_key,
            model=profile.model,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
            timeout_seconds=profile.timeout_seconds,
            retries=profile.retries,
        )
        try:
            models = await client.list_models()
        finally:
            await client.close()
        return ModelListResponse(models=models)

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
    run = await container.repository.get_run(run_id)
    return RunDetail(
        run=run,
        pending_permission=await container.repository.get_pending_permission(run_id),
        pending_user_input=await container.repository.get_pending_user_request(run_id),
        files=await container.repository.list_uploaded_files(run_id),
        artifacts=await container.repository.list_artifacts(run_id),
        active_skills=await container.repository.list_active_skills(run_id),
        steps=await container.repository.list_steps(run_id),
        dataset_versions=await container.repository.list_dataset_versions(run_id),
        reviews=await container.repository.list_reviews(run_id),
        visual_evidence=await container.repository.list_visual_evidence(run_id),
        vision_consent=await container.repository.get_vision_consent(run_id),
        paradigm=container.paradigms.get(run.goal.constraints.paradigm_id),
    )


async def _resolve_eeg_upload(
    container: AppContainer, run_id: str, file_id: str
) -> tuple[UploadedFile, Path]:
    await container.repository.get_run(run_id)
    uploaded = next(
        (
            item
            for item in await container.repository.list_uploaded_files(run_id)
            if item.file_id == file_id
        ),
        None,
    )
    if uploaded is None:
        raise NotFoundError(f"Uploaded file not found in run: {file_id}")
    if not uploaded.original_name.lower().endswith((".cnt", ".edf", ".vhdr", ".set", ".mat")):
        raise EegParseError(
            "Only .cnt, .edf, .vhdr, .set, and .mat uploads can be used as EEG datasets"
        )
    path = container.workspace.resolve_relative(run_id, uploaded.relative_path)
    return uploaded, path


async def _inspection_metadata(
    container: AppContainer, run_id: str, uploaded: UploadedFile
) -> dict[str, Any] | None:
    """Return summary metadata only when it came from inspecting this exact upload."""

    steps = await container.repository.list_steps(run_id)
    artifacts = await container.repository.list_artifacts(run_id)
    summary = next(
        (
            artifact
            for artifact in artifacts
            if artifact.relative_path.startswith("artifacts/eeg_dataset_summary_")
            and artifact.relative_path.endswith(".json")
            and artifact.created_by_step
            and any(
                step.step_id == artifact.created_by_step
                and step.plan.tool_name == "inspect_eeg_bundle"
                and step.plan.tool_input.get("path") == uploaded.relative_path
                for step in steps
            )
        ),
        None,
    )
    if summary is None:
        return None
    path = container.workspace.resolve_relative(run_id, summary.relative_path)
    if not path.is_file() or path.is_symlink():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


app = create_app()
