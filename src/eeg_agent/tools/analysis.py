"""Behavioral, ERP, TFR, statistics, and final bundle tools."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import html
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import matplotlib
import mne as mne  # type: ignore[import-untyped]
import numpy as np
from pydantic import BaseModel, Field
from scipy.io import loadmat  # type: ignore[import-untyped]
from scipy.io.matlab import MatReadError  # type: ignore[import-untyped]

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.domain import ArtifactReference, ObservationStatus, PermissionLevel, ToolSpec
from eeg_agent.paradigms import (
    ParadigmConfig,
    ParadigmRegistry,
    default_paradigm_registry,
    normalize_event_code,
)
from eeg_agent.provenance import build_provenance
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext, resolve_run_paradigm
from .builtins import ToolInput
from .matlab import MatlabRunner
from .staged import _register_visuals, _run_action_publish_evidence

matplotlib.use("Agg")
from matplotlib import pyplot as plt

# Compatibility views used by older callers/tests. Runtime analysis never relies on
# these constants; it resolves the paradigm selected by the current Run.
_LEGACY_PARADIGM = default_paradigm_registry().get("sub03-ui")
CONDITIONS = _LEGACY_PARADIGM.event_to_condition
ERP_COMPONENTS = {
    name: (component.time_window_seconds, component.roi_channels)
    for name, component in _LEGACY_PARADIGM.erp.components.items()
}


class AnalysisArtifactsOutput(BaseModel):
    result: dict[str, Any]
    artifacts: list[ArtifactReference]


class BehaviorInput(ToolInput):
    path: str
    ui_events: list[str] | None = None
    correct_response: str | None = None
    incorrect_response: str | None = None
    correct_responses: list[str] | None = None
    incorrect_responses: list[str] | None = None
    boundary_events: list[str] | None = None
    bootstrap_iterations: int = Field(default=2_000, ge=100, le=20_000)
    random_seed: int = 20260604


class AnalyzeBehaviorTool:
    input_model = BehaviorInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="analyze_behavior",
        description=(
            "Analyze behavior from a continuous SET/VHDR event stream, or from an epoched SET "
            "that carries audited condition/response/RT metadata. Pair each condition event with "
            "the first subsequent configured response before the next condition or boundary."
        ),
        input_schema=BehaviorInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=600,
    )

    def __init__(self, paradigms: ParadigmRegistry | None = None) -> None:
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = BehaviorInput.model_validate(tool_input)
        paradigm = await _run_paradigm(context, self.paradigms)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        rows = await asyncio.to_thread(_behavior_rows, source, request, paradigm)
        result = _behavior_summary(rows, request, paradigm)
        result.update(
            {
                "paradigm_id": paradigm.paradigm_id,
                "paradigm_name": paradigm.name,
                "paradigm_hash": paradigm.config_hash,
            }
        )
        artifacts = await _publish_result_table(
            context,
            "behavior",
            result,
            rows,
            fieldnames=[
                "condition_code",
                "condition",
                "latency_s",
                "response",
                "correct",
                "rt_ms",
                "exclusion_reason",
            ],
        )
        return AnalysisArtifactsOutput(result=result, artifacts=artifacts)


class ErpWorkbenchInput(ToolInput):
    path: str


class AnalyzeErpWorkbenchTool:
    input_model = ErpWorkbenchInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="analyze_erp",
        description=(
            "Analyze paradigm-defined conditions, ERP ROI/windows, topographies, effect sizes, "
            "bootstrap intervals and exploratory within-subject permutations."
        ),
        input_schema=ErpWorkbenchInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=1800,
    )

    def __init__(self, paradigms: ParadigmRegistry | None = None) -> None:
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = ErpWorkbenchInput.model_validate(tool_input)
        paradigm = await _run_paradigm(context, self.paradigms)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        staging = context.workspace.staging_path(context.run_id, f"erp-{uuid4().hex[:12]}")
        await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=False)
        result, rows = await asyncio.to_thread(
            _analyze_erp,
            source,
            staging,
            paradigm,
        )
        json_path = staging / "erp_result.json"
        csv_path = staging / "erp_components.csv"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_csv(csv_path, rows)
        entries = [
            ArtifactPublication(json_path, json_path.name, "json", "ERP structured results"),
            ArtifactPublication(csv_path, csv_path.name, "csv", "ERP component statistics"),
        ]
        entries.extend(
            ArtifactPublication(path, path.name, "png", f"ERP figure: {path.stem}")
            for path in staging.glob("*.png")
        )
        artifacts = await _publish(context, entries, prefix="erp")
        return AnalysisArtifactsOutput(result=result, artifacts=artifacts)


class TfrInput(ToolInput):
    path: str


class AnalyzeTfrTool:
    input_model = TfrInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="analyze_tfr",
        description="Compute EEGLAB newtimef ERSP/ITC and theta/alpha summaries.",
        input_schema=TfrInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=7200,
    )

    def __init__(
        self,
        runner: MatlabRunner,
        paradigms: ParadigmRegistry | None = None,
    ) -> None:
        self.runner = runner
        self.paradigms = paradigms or default_paradigm_registry()

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = TfrInput.model_validate(tool_input)
        paradigm = await _run_paradigm(context, self.paradigms)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        requested_window_ms = [value * 1_000 for value in paradigm.tfr.epoch_window_seconds]
        execution_window_ms = await asyncio.to_thread(
            _effective_tfr_window_ms,
            source,
            requested_window_ms,
        )
        config = {
            "path": str(source),
            "channels": paradigm.tfr.channels,
            "event_types": [
                code
                for condition_id in (paradigm.tfr.conditions or paradigm.conditions)
                for code in paradigm.conditions[condition_id].event_codes
            ],
            "frequency_hz": list(paradigm.tfr.frequency_hz),
            "time_window_ms": execution_window_ms,
            "requested_time_window_ms": requested_window_ms,
            "baseline_ms": [value * 1_000 for value in paradigm.tfr.baseline_window_seconds],
            "summary_window_ms": [value * 1_000 for value in paradigm.tfr.summary_window_seconds],
            "cycles": list(paradigm.tfr.cycles),
            "condition_labels": {
                code: paradigm.conditions[condition_id].label
                for condition_id in paradigm.conditions
                for code in paradigm.conditions[condition_id].event_codes
            },
            "bands": {
                name: band.model_dump(mode="json") for name, band in paradigm.tfr.bands.items()
            },
            "paradigm_id": paradigm.paradigm_id,
            "paradigm_hash": paradigm.config_hash,
        }
        artifacts, result = await _run_action_publish_evidence(
            context,
            self.runner,
            "tfr_analyze",
            config,
            timeout_seconds=7200,
        )
        return AnalysisArtifactsOutput(result=result, artifacts=artifacts)


class AssembleBundleInput(ToolInput):
    dataset_version_id: str
    title: str = "单被试 EEG 完整分析报告"
    narrative_report_path: str | None = None
    narrative_result_path: str | None = None
    superseded_artifact_paths: list[str] = Field(default_factory=list)


class AssembleAnalysisBundleTool:
    input_model = AssembleBundleInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="assemble_analysis_bundle",
        description="Assemble evidence-bound Markdown, bindings and SHA-256 manifest.",
        input_schema=AssembleBundleInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=600,
    )

    def __init__(
        self,
        paradigms: ParadigmRegistry | None = None,
        *,
        rag_enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.paradigms = paradigms or default_paradigm_registry()
        self._rag_enabled = rag_enabled or (lambda: True)

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = AssembleBundleInput.model_validate(tool_input)
        paradigm = await _run_paradigm(context, self.paradigms)
        version = await context.repository.get_dataset_version(request.dataset_version_id)
        if version.run_id != context.run_id:
            raise WorkspaceError("Dataset version does not belong to this run")
        all_artifacts = await context.repository.list_artifacts(context.run_id)
        artifact_paths = {item.relative_path for item in all_artifacts}
        unknown_superseded = set(request.superseded_artifact_paths) - artifact_paths
        if unknown_superseded:
            raise WorkspaceError(
                f"Superseded artifacts are not in the current run: {sorted(unknown_superseded)}"
            )
        rag_enabled = bool(self._rag_enabled())
        artifacts = (
            all_artifacts
            if rag_enabled
            else [item for item in all_artifacts if not _is_rag_artifact(item)]
        )
        reviews = await context.repository.list_reviews(context.run_id)
        versions = await context.repository.list_dataset_versions(context.run_id)
        provenance = await build_provenance(
            repository=context.repository,
            run_id=context.run_id,
            paradigm=paradigm,
            versions=versions,
        )
        narrative, narrative_claims = _load_narrative_evidence(
            context,
            artifacts,
            request.narrative_report_path,
            request.narrative_result_path,
        )
        manifest_rows = [
            {
                "path": item.relative_path,
                "sha256": item.sha256,
                "size_bytes": item.size_bytes,
                "type": item.artifact_type,
            }
            for item in artifacts
        ]
        claims = [
            *_structured_claims(context, artifacts),
            *narrative_claims,
            *(_rag_literature_claims(context, artifacts) if rag_enabled else []),
        ]
        bindings = _report_bindings(artifacts, claims, include_rag=rag_enabled)
        rag_steps = await context.repository.list_steps(context.run_id) if rag_enabled else []
        literature_section = (
            _literature_report_section(context, artifacts, steps=rag_steps) if rag_enabled else ""
        )
        report = _markdown_report(
            request.title,
            paradigm,
            version.version_id,
            reviews,
            versions,
            artifacts,
            bindings,
            claims,
            narrative,
            literature_section,
            request.superseded_artifact_paths,
        )
        staging = context.workspace.staging_path(context.run_id, f"bundle-{uuid4().hex[:12]}")
        staging.mkdir(parents=True, exist_ok=False)
        paths = {
            "report.md": report,
            "report_bindings.json": json.dumps(bindings, ensure_ascii=False, indent=2),
            "review_decisions.json": json.dumps(
                [item.model_dump(mode="json") for item in reviews],
                ensure_ascii=False,
                indent=2,
            ),
            "dataset_versions.json": json.dumps(
                [item.model_dump(mode="json") for item in versions],
                ensure_ascii=False,
                indent=2,
            ),
            "provenance.json": json.dumps(provenance, ensure_ascii=False, indent=2),
        }
        entries = []
        for name, content in paths.items():
            path = staging / name
            path.write_text(content, encoding="utf-8")
            entries.append(
                ArtifactPublication(
                    path,
                    name,
                    path.suffix.lstrip("."),
                    f"Final analysis bundle: {name}",
                )
            )
            manifest_rows.append(
                {
                    "path": f"artifacts/{name}",
                    "sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "size_bytes": len(content.encode()),
                    "type": path.suffix.lstrip("."),
                }
            )
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "run_id": context.run_id,
                    "dataset_version_id": version.version_id,
                    "paradigm_id": paradigm.paradigm_id,
                    "paradigm_hash": paradigm.config_hash,
                    "files": manifest_rows,
                    "superseded_artifacts": request.superseded_artifact_paths,
                    "pdf": "unavailable",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        entries.append(
            ArtifactPublication(
                manifest_path,
                manifest_path.name,
                "json",
                "Final analysis bundle: manifest.json",
            )
        )
        published = await _publish(context, entries, prefix=None)
        published_paths = {item.relative_path for item in published}

        def bundle_path(stem: str) -> str:
            exact = f"artifacts/{stem}"
            if exact in published_paths:
                return exact
            candidates = sorted(
                path
                for path in published_paths
                if Path(path).name.startswith(f"{Path(stem).stem}_")
                and Path(path).suffix == Path(stem).suffix
            )
            if not candidates:
                raise WorkspaceError(f"Published bundle artifact is missing: {stem}")
            return candidates[-1]

        return AnalysisArtifactsOutput(
            result={
                "dataset_version_id": version.version_id,
                "paradigm_id": paradigm.paradigm_id,
                "report": bundle_path("report.md"),
                "bindings": bundle_path("report_bindings.json"),
                "manifest": bundle_path("manifest.json"),
                "provenance": bundle_path("provenance.json"),
                "superseded_artifacts": request.superseded_artifact_paths,
                "pdf": "unavailable",
            },
            artifacts=published,
        )


def _read_raw(source: Path) -> Any:
    suffix = source.suffix.lower()
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(source, preload=False, verbose="ERROR")
    if suffix == ".set":
        return mne.io.read_raw_eeglab(source, preload=False, verbose="ERROR")
    raise WorkspaceError("Behavior analysis requires continuous VHDR or SET")


async def _run_paradigm(
    context: ToolContext,
    registry: ParadigmRegistry,
) -> ParadigmConfig:
    return await resolve_run_paradigm(context, registry)


def _normalize_event(value: str) -> str:
    return normalize_event_code(value)


def _behavior_settings(
    request: BehaviorInput,
    paradigm: ParadigmConfig,
) -> tuple[list[str], set[str], set[str], set[str]]:
    events = request.ui_events or paradigm.analysis_event_codes
    correct = request.correct_responses or (
        [request.correct_response]
        if request.correct_response is not None
        else paradigm.responses.correct
    )
    incorrect = request.incorrect_responses or (
        [request.incorrect_response]
        if request.incorrect_response is not None
        else paradigm.responses.incorrect
    )
    boundaries = request.boundary_events or paradigm.responses.boundary
    return (
        [normalize_event_code(value) for value in events],
        {normalize_event_code(value) for value in correct},
        {normalize_event_code(value) for value in incorrect},
        {normalize_event_code(value).casefold() for value in boundaries},
    )


def _behavior_rows(
    source: Path,
    request: BehaviorInput,
    paradigm: ParadigmConfig | None = None,
) -> list[dict[str, Any]]:
    resolved_paradigm = paradigm or _LEGACY_PARADIGM
    if source.suffix.lower() == ".set":
        metadata_rows = _behavior_rows_from_epoch_metadata(source, request, resolved_paradigm)
        if metadata_rows is not None:
            return metadata_rows
        if _eeglab_set_is_epoched(source):
            raise WorkspaceError(
                "Behavior analysis cannot use an epoched EEGLAB SET without audited response "
                "metadata. Use the parent continuous ICA-clean Dataset Version, or recreate "
                "epochs with attach_response_metadata enabled for the selected paradigm."
            )
        try:
            raw = _read_raw(source)
        except TypeError as exc:
            if "number of trials" not in str(exc):
                raise
            # Flattened EEGLAB/MNE epoch labels such as ``square/rt`` do not
            # preserve a reliable response latency.  Treating only the exact
            # ``square`` label as a trial silently selects the unanswered
            # epochs and produces a scientifically inverted result.
            raise WorkspaceError(
                "Behavior analysis cannot reconstruct responses from flattened epoched SET "
                "event labels. Use the parent continuous ICA-clean Dataset Version, or recreate "
                "epochs with audited response metadata."
            ) from exc
        else:
            events = sorted(
                (
                    float(onset),
                    _normalize_event(description),
                )
                for onset, description in zip(
                    raw.annotations.onset, raw.annotations.description, strict=True
                )
            )
            raw.close()
    else:
        raw = _read_raw(source)
        events = sorted(
            (
                float(onset),
                _normalize_event(description),
            )
            for onset, description in zip(
                raw.annotations.onset, raw.annotations.description, strict=True
            )
        )
        raw.close()
    event_types, correct_responses, incorrect_responses, boundary_events = _behavior_settings(
        request,
        resolved_paradigm,
    )
    ui = set(event_types)
    responses = correct_responses | incorrect_responses
    rows: list[dict[str, Any]] = []
    for index, (onset, code) in enumerate(events):
        if code not in ui:
            continue
        response: tuple[float, str] | None = None
        for next_onset, next_code in events[index + 1 :]:
            if next_code in ui or next_code.casefold() in boundary_events:
                break
            if next_code in responses:
                response = (next_onset, next_code)
                break
        rows.append(
            {
                "condition_code": code,
                "condition": resolved_paradigm.event_to_condition.get(code, f"event_{code}"),
                "latency_s": onset,
                "response": response[1] if response else None,
                "correct": bool(response and response[1] in correct_responses),
                "rt_ms": ((response[0] - onset) * 1_000 if response is not None else None),
                "exclusion_reason": (
                    None if response is not None else "missing_response_before_next_ui_or_boundary"
                ),
            }
        )
    return rows


def _eeglab_set_is_epoched(source: Path) -> bool:
    """Detect ordinary EEGLAB epoched SET files without loading signal data."""

    try:
        payload = loadmat(
            source,
            squeeze_me=True,
            struct_as_record=False,
            variable_names=["trials"],
        )
    except (OSError, ValueError, NotImplementedError, MatReadError):
        return False
    raw_trials = payload.get("trials")
    if raw_trials is None:
        return False
    try:
        return int(np.asarray(raw_trials).reshape(-1)[0]) > 1
    except (TypeError, ValueError, IndexError):
        return False


def _behavior_rows_from_epoch_metadata(
    source: Path,
    request: BehaviorInput,
    paradigm: ParadigmConfig,
) -> list[dict[str, Any]] | None:
    """Read response metadata attached by the audited MATLAB epoch action.

    Stimulus-locked EEGLAB epochs do not retain response events in MNE's flattened event table.
    The workbench therefore stores their immutable provenance on each EEG.epoch entry.
    """

    try:
        payload = loadmat(
            source,
            squeeze_me=True,
            struct_as_record=False,
            variable_names=["epoch"],
        )
    except (OSError, ValueError, NotImplementedError, MatReadError):
        return None
    epochs = payload.get("epoch")
    if epochs is None:
        return None
    entries = np.atleast_1d(epochs).reshape(-1)
    required = {"condition_code", "response_code", "rt_ms"}
    if not entries.size or not required <= set(getattr(entries[0], "_fieldnames", [])):
        return None
    event_types, correct_responses, incorrect_responses, _boundaries = _behavior_settings(
        request, paradigm
    )
    ui = set(event_types)
    responses = correct_responses | incorrect_responses
    rows: list[dict[str, Any]] = []
    for entry in entries:
        code = _normalize_event(str(entry.condition_code))
        if code not in ui:
            continue
        raw_response = str(entry.response_code).strip()
        response = _normalize_event(raw_response) if raw_response else None
        if response not in responses:
            response = None
        raw_rt = float(entry.rt_ms)
        rt_ms = raw_rt if response is not None and np.isfinite(raw_rt) else None
        rows.append(
            {
                "condition_code": code,
                "condition": paradigm.event_to_condition.get(code, f"event_{code}"),
                "latency_s": None,
                "response": response,
                "correct": bool(response and response in correct_responses),
                "rt_ms": rt_ms,
                "exclusion_reason": (
                    None if response is not None else "missing_response_before_next_ui_or_boundary"
                ),
            }
        )
    return rows


def _behavior_summary(
    rows: list[dict[str, Any]],
    request: BehaviorInput,
    paradigm: ParadigmConfig | None = None,
) -> dict[str, Any]:
    resolved_paradigm = paradigm or _LEGACY_PARADIGM
    _events, _correct, incorrect_responses, _boundaries = _behavior_settings(
        request,
        resolved_paradigm,
    )
    rng = np.random.default_rng(request.random_seed)
    result: dict[str, Any] = {"total_trials": len(rows), "conditions": {}}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    for condition, items in grouped.items():
        rt = np.array(
            [item["rt_ms"] for item in items if item["rt_ms"] is not None],
            dtype=float,
        )
        boots = (
            np.array(
                [
                    np.mean(rng.choice(rt, size=len(rt), replace=True))
                    for _ in range(request.bootstrap_iterations)
                ]
            )
            if len(rt)
            else np.array([])
        )
        result["conditions"][condition] = {
            "trials": len(items),
            "responses": int(sum(item["response"] is not None for item in items)),
            "correct": int(sum(item["correct"] for item in items)),
            "errors": int(sum(item["response"] in incorrect_responses for item in items)),
            "excluded": int(sum(item["exclusion_reason"] is not None for item in items)),
            "exclusion_reasons": {
                "missing_response_before_next_ui_or_boundary": int(
                    sum(
                        item["exclusion_reason"] == "missing_response_before_next_ui_or_boundary"
                        for item in items
                    )
                )
            },
            "accuracy": float(np.mean([item["correct"] for item in items])),
            "response_rate": float(np.mean([item["response"] is not None for item in items])),
            "accuracy_interpretation": (
                "correct_response_proportion"
                if incorrect_responses
                else "response_proportion_no_incorrect_marker_configured"
            ),
            "rt_mean_ms": float(np.mean(rt)) if len(rt) else None,
            "rt_median_ms": float(np.median(rt)) if len(rt) else None,
            "rt_sd_ms": float(np.std(rt, ddof=1)) if len(rt) > 1 else None,
            "rt_bootstrap_ci95_ms": (
                [float(value) for value in np.quantile(boots, [0.025, 0.975])]
                if len(boots)
                else None
            ),
        }
    return result


def _analyze_erp(
    source: Path,
    staging: Path,
    paradigm: ParadigmConfig | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resolved_paradigm = paradigm or _LEGACY_PARADIGM
    epochs = mne.read_epochs_eeglab(source, verbose="ERROR")
    condition_epochs: dict[str, Any] = {}
    for condition_id in resolved_paradigm.erp.conditions:
        condition_config = resolved_paradigm.conditions[condition_id]
        accepted_codes = set(condition_config.event_codes)
        matches = [key for key in epochs.event_id if _normalize_event(key) in accepted_codes]
        if matches:
            condition_epochs[condition_id] = epochs[matches]
    reference_name = resolved_paradigm.erp.reference_condition
    for aggregate_name, members in resolved_paradigm.erp.aggregates.items():
        selected = [condition_epochs[name] for name in members if name in condition_epochs]
        if selected:
            condition_epochs[aggregate_name] = mne.concatenate_epochs(selected)
    if not condition_epochs:
        raise WorkspaceError(
            "ERP epochs do not contain any configured analysis condition for "
            f"paradigm {resolved_paradigm.paradigm_id}"
        )
    comparison_available = reference_name in condition_epochs and any(
        name != reference_name for name in condition_epochs
    )
    comparison_reference: str | None = reference_name if comparison_available else None
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(resolved_paradigm.erp.random_seed)
    p_values: list[float] = []
    p_row_indices: list[int] = []
    for component, component_config in resolved_paradigm.erp.components.items():
        window = component_config.time_window_seconds
        roi = component_config.roi_channels
        available = [channel for channel in roi if channel in epochs.ch_names]
        if not available:
            continue
        trial_values: dict[str, np.ndarray[Any, Any]] = {}
        for condition_name, selected in condition_epochs.items():
            data = selected.copy().pick(available).get_data(tmin=window[0], tmax=window[1])
            trial_values[condition_name] = data.mean(axis=(1, 2)) * 1e6
        if not comparison_available:
            for condition_name, values in trial_values.items():
                boots = np.array(
                    [
                        np.mean(rng.choice(values, len(values), replace=True))
                        for _ in range(resolved_paradigm.erp.bootstrap_iterations)
                    ]
                )
                rows.append(
                    {
                        "component": component,
                        "condition": condition_name,
                        "reference": None,
                        "n_condition": len(values),
                        "n_reference": 0,
                        "condition_mean_uv": float(np.mean(values)),
                        "reference_mean_uv": None,
                        "mean_difference_uv": None,
                        "cohens_d": None,
                        "bootstrap_ci95_uv": [
                            float(value) for value in np.quantile(boots, [0.025, 0.975])
                        ],
                        "permutation_p_exploratory": None,
                        "permutation_p_holm": None,
                        "analysis_mode": "single_condition_descriptive",
                    }
                )
            continue
        if comparison_reference is None:
            continue
        reference = trial_values[comparison_reference]
        for condition_name, values in trial_values.items():
            if condition_name == comparison_reference:
                continue
            diff = float(np.mean(values) - np.mean(reference))
            pooled = np.sqrt(
                (
                    (len(values) - 1) * np.var(values, ddof=1)
                    + (len(reference) - 1) * np.var(reference, ddof=1)
                )
                / max(1, len(values) + len(reference) - 2)
            )
            effect = diff / pooled if pooled else 0.0
            boots = np.array(
                [
                    np.mean(rng.choice(values, len(values), replace=True))
                    - np.mean(rng.choice(reference, len(reference), replace=True))
                    for _ in range(resolved_paradigm.erp.bootstrap_iterations)
                ]
            )
            combined = np.concatenate([values, reference])
            observed = abs(diff)
            exceed = 0
            for _ in range(resolved_paradigm.erp.permutation_iterations):
                permuted = rng.permutation(combined)
                delta = abs(np.mean(permuted[: len(values)]) - np.mean(permuted[len(values) :]))
                exceed += delta >= observed
            permutation_p = (exceed + 1) / (resolved_paradigm.erp.permutation_iterations + 1)
            row: dict[str, Any] = {
                "component": component,
                "condition": condition_name,
                "reference": comparison_reference,
                "n_condition": len(values),
                "n_reference": len(reference),
                "condition_mean_uv": float(np.mean(values)),
                "reference_mean_uv": float(np.mean(reference)),
                "mean_difference_uv": diff,
                "cohens_d": float(effect),
                "bootstrap_ci95_uv": [float(value) for value in np.quantile(boots, [0.025, 0.975])],
                "permutation_p_exploratory": permutation_p,
            }
            p_values.append(permutation_p)
            p_row_indices.append(len(rows))
            rows.append(row)
    corrected = _holm(p_values)
    for index, value in zip(p_row_indices, corrected, strict=True):
        rows[index]["permutation_p_holm"] = value
    _plot_erps(
        condition_epochs,
        staging / "erp_conditions.png",
        resolved_paradigm.erp.plot_channels,
    )
    if comparison_available:
        assert comparison_reference is not None
        _plot_difference(
            condition_epochs,
            staging / "erp_differences.png",
            comparison_reference,
            resolved_paradigm.erp.difference_channel,
        )
        _plot_topographies(
            condition_epochs,
            staging / "erp_topographies.png",
            comparison_reference,
            resolved_paradigm.erp.topography_times_seconds,
        )
    return {
        "paradigm_id": resolved_paradigm.paradigm_id,
        "paradigm_name": resolved_paradigm.name,
        "paradigm_hash": resolved_paradigm.config_hash,
        "reference_condition": (reference_name if reference_name in condition_epochs else None),
        "configured_reference_condition": reference_name,
        "comparison_available": comparison_available,
        "analysis_mode": (
            "reference_contrast" if comparison_available else "single_condition_descriptive"
        ),
        "limitations": (
            []
            if comparison_available
            else [
                "The configured reference condition is absent; results are descriptive "
                "condition-locked ERP estimates without a contrast or significance test."
            ]
        ),
        "conditions": {name: len(selected) for name, selected in condition_epochs.items()},
        "components": rows,
        "epoch_window_seconds": resolved_paradigm.erp.epoch_window_seconds,
        "baseline_window_seconds": resolved_paradigm.erp.baseline_window_seconds,
        "bootstrap_iterations": resolved_paradigm.erp.bootstrap_iterations,
        "permutation_iterations": resolved_paradigm.erp.permutation_iterations,
        "random_seed": resolved_paradigm.erp.random_seed,
        "inference_scope": "within-subject exploratory; not population inference",
    }, rows


def _effective_tfr_window_ms(
    source: Path,
    requested_window_ms: list[float],
) -> list[float]:
    """Clamp a configured epoch window to an equivalent sampled EEGLAB window.

    EEGLAB represents an N-point epoch with the final time at start + (N-1)/sfreq.
    A configured inclusive endpoint can therefore be short by one sample after epoching.
    Only this one-sample discretization is accepted; larger mismatches remain visible to
    the audited MATLAB validation.
    """

    try:
        epochs = mne.read_epochs_eeglab(source, verbose="ERROR")
        actual = [float(epochs.times[0] * 1_000), float(epochs.times[-1] * 1_000)]
        sample_ms = 1_000.0 / float(epochs.info["sfreq"])
    except (OSError, RuntimeError, TypeError, ValueError, IndexError):
        return requested_window_ms
    tolerance = sample_ms + 1e-6
    if (
        actual[0] > requested_window_ms[0] + tolerance
        or actual[1] < requested_window_ms[1] - tolerance
    ):
        return requested_window_ms
    return [
        max(requested_window_ms[0], actual[0]),
        min(requested_window_ms[1], actual[1]),
    ]


def _holm(values: list[float]) -> list[float]:
    if not values:
        return []
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank_index, original_index in enumerate(order):
        candidate = min(1.0, (len(values) - rank_index) * values[original_index])
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted.tolist()


def _plot_erps(
    conditions: dict[str, Any],
    path: Path,
    channels: list[str] | None = None,
) -> None:
    configured = channels or ["Fz", "Pz", "Oz"]
    available = [
        channel
        for channel in configured
        if any(channel in epochs.ch_names for epochs in conditions.values())
    ]
    if not available:
        available = [conditions[next(iter(conditions))].ch_names[0]]
    fig, axes = plt.subplots(len(available), 1, figsize=(11, 3 + 2.5 * len(available)), sharex=True)
    axes_array = np.atleast_1d(axes)
    for axis, channel in zip(axes_array, available, strict=True):
        for name, epochs in conditions.items():
            if channel not in epochs.ch_names:
                continue
            evoked = epochs.average().copy().pick([channel])
            axis.plot(evoked.times * 1_000, evoked.data[0] * 1e6, label=name)
        axis.axvline(0, color="black", linewidth=0.7)
        axis.set_ylabel(f"{channel} (µV)")
        axis.legend(fontsize=7, ncol=3)
    axes_array[-1].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_difference(
    conditions: dict[str, Any],
    path: Path,
    reference_condition: str,
    channel: str | None,
) -> None:
    reference = conditions[reference_condition].average()
    selected_channel = channel if channel in reference.ch_names else reference.ch_names[0]
    fig, axis = plt.subplots(figsize=(11, 5))
    for name, epochs in conditions.items():
        if name == reference_condition or selected_channel not in epochs.ch_names:
            continue
        difference = (
            mne.combine_evoked([epochs.average(), reference], weights=[1, -1])
            .copy()
            .pick([selected_channel])
        )
        axis.plot(difference.times * 1_000, difference.data[0] * 1e6, label=name)
    axis.axvline(0, color="black", linewidth=0.7)
    axis.set(xlabel="Time (ms)", ylabel=f"Difference at {selected_channel} (µV)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_topographies(
    conditions: dict[str, Any],
    path: Path,
    reference_condition: str,
    times: list[float],
) -> None:
    reference = conditions[reference_condition].average()
    plot_times = times
    comparisons = [
        (name, epochs) for name, epochs in conditions.items() if name != reference_condition
    ]
    fig, axes = plt.subplots(
        max(1, len(comparisons)),
        len(plot_times),
        figsize=(3 * len(plot_times), 3 * max(1, len(comparisons))),
    )
    axes_array = np.asarray(axes, dtype=object).reshape(
        max(1, len(comparisons)),
        len(plot_times),
    )
    for row, (name, epochs) in enumerate(comparisons):
        difference = mne.combine_evoked([epochs.average(), reference], weights=[1, -1])
        for column, time in enumerate(plot_times):
            difference.plot_topomap(
                times=time,
                axes=axes_array[row, column],
                show=False,
                colorbar=False,
            )
            axes_array[row, column].set_title(f"{name}\n{time * 1000:.0f} ms")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


async def _publish_result_table(
    context: ToolContext,
    stem: str,
    result: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    fieldnames: list[str],
) -> list[ArtifactReference]:
    staging = context.workspace.staging_path(context.run_id, f"{stem}-{uuid4().hex[:12]}")
    staging.mkdir(parents=True, exist_ok=False)
    json_path = staging / f"{stem}_result.json"
    csv_path = staging / f"{stem}_trials.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return await _publish(
        context,
        [
            ArtifactPublication(json_path, json_path.name, "json", f"{stem} results"),
            ArtifactPublication(csv_path, csv_path.name, "csv", f"{stem} trial table"),
        ],
        prefix=stem,
    )


async def _publish(
    context: ToolContext,
    entries: list[ArtifactPublication],
    *,
    prefix: str | None,
) -> list[ArtifactReference]:
    token = uuid4().hex[:10]
    normalized: list[ArtifactPublication] = []
    reserved: set[str] = set()
    for entry in entries:
        name = f"{prefix}_{token}_{entry.name}" if prefix else entry.name
        target = context.workspace.artifact_path(context.run_id, name)
        if prefix is None and (target.exists() or name in reserved):
            suffix = context.step_id.removeprefix("step_")[:8]
            path = Path(name)
            name = f"{path.stem}_{suffix}{path.suffix}"
            counter = 2
            while (
                context.workspace.artifact_path(context.run_id, name).exists() or name in reserved
            ):
                name = f"{path.stem}_{suffix}_{counter}{path.suffix}"
                counter += 1
        normalized.append(
            ArtifactPublication(entry.source, name, entry.artifact_type, entry.description)
        )
        reserved.add(name)
    artifacts = await ArtifactPublisher(context.repository, context.workspace).publish(
        run_id=context.run_id, step_id=context.step_id, entries=normalized
    )
    await _register_visuals(context, artifacts)
    return [
        ArtifactReference(
            relative_path=item.relative_path,
            sha256=item.sha256,
            artifact_type=item.artifact_type,
        )
        for item in artifacts
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _structured_claims(context: ToolContext, artifacts: list[Any]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for item in artifacts:
        if item.artifact_type != "json" or "_result" not in item.relative_path:
            continue
        path = context.workspace.resolve_relative(context.run_id, item.relative_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "behavior" in item.relative_path and isinstance(payload, dict):
            text = f"行为分析包含 {payload.get('total_trials', '未知')} 个范式配置可识别试次。"
        elif "erp" in item.relative_path and isinstance(payload, dict):
            counts = payload.get("conditions", {})
            text = f"ERP 条件试次数为 {json.dumps(counts, ensure_ascii=False)}。"
        elif "tfr" in item.relative_path and isinstance(payload, dict):
            text = f"ERSP/ITC 结构化摘要包含 {len(payload.get('summary', []))} 个通道×条件条目。"
        else:
            continue
        claims.append(
            {
                "claim_id": f"claim_{len(claims) + 1}",
                "text": text,
                "artifact_id": item.artifact_id,
            }
        )
    return claims


def _rag_literature_claims(
    context: ToolContext,
    artifacts: list[Any],
) -> list[dict[str, Any]]:
    """Create conservative, automatically bound literature claims.

    These claims describe the existence and intended use of retrieved literature.
    They never convert literature into an observed fact about the current subject.
    This gives ``report_bindings.json`` a deterministic RAG anchor even when the
    report-writing model omits citation fields from its own narrative-claims JSON.
    """

    claims: list[dict[str, Any]] = []
    for artifact in artifacts:
        name = Path(artifact.relative_path).name
        if not name.startswith("rag_evidence_") or not name.endswith(".json"):
            continue
        path = context.workspace.resolve_relative(context.run_id, artifact.relative_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        citations = payload.get("citations", [])
        if not isinstance(citations, list):
            citations = []
        citation_ids = [
            item["citation_id"]
            for item in citations
            if isinstance(item, dict)
            and isinstance(item.get("citation_id"), str)
            and item["citation_id"]
        ]
        if not citation_ids:
            continue
        status = str(payload.get("status") or "unknown")
        condition_match = payload.get("condition_match", {})
        overall = (
            str(condition_match.get("overall") or "not_assessed")
            if isinstance(condition_match, dict)
            else "not_assessed"
        )
        claims.append(
            {
                "claim_id": f"literature_claim_{len(claims) + 1}",
                "text": (
                    f"RAG 检索形成 {len(citation_ids)} 条可追溯引用"
                    f"（status={status}, condition_match={overall}），"
                    "用于当前报告的专业背景、机制与方法学解释；"
                    "这些文献证据不替代当前 Run 的 ERP/TFR 数值事实。"
                ),
                "structured_evidence_paths": [],
                "visual_evidence_paths": [],
                "literature_evidence_paths": [artifact.relative_path],
                "citation_ids": list(dict.fromkeys(citation_ids)),
            }
        )
    return claims


def _is_rag_artifact(item: Any) -> bool:
    name = Path(item.relative_path).name
    return item.artifact_type in {
        "rag_evidence",
        "rag_raw_evidence",
        "rag_claim_check",
    } or name.startswith(("rag_evidence_", "rag_raw_evidence_", "rag_claim_check_"))


def _report_bindings(
    artifacts: list[Any],
    claims: list[dict[str, Any]] | None = None,
    *,
    include_rag: bool = True,
) -> dict[str, Any]:
    structured = [
        {
            "artifact_id": item.artifact_id,
            "path": item.relative_path,
            "sha256": item.sha256,
        }
        for item in artifacts
        if item.artifact_type in {"json", "csv"}
    ]
    visual = [
        {
            "artifact_id": item.artifact_id,
            "path": item.relative_path,
            "sha256": item.sha256,
        }
        for item in artifacts
        if item.artifact_type in {"png", "jpg", "jpeg"}
    ]
    literature = [
        {
            "artifact_id": item.artifact_id,
            "path": item.relative_path,
            "sha256": item.sha256,
        }
        for item in artifacts
        if include_rag
        and (
            item.artifact_type == "rag_evidence"
            or Path(item.relative_path).name.startswith(("rag_evidence_", "rag_claim_check_"))
        )
    ]
    bound_claims = []
    for claim in claims or []:
        evidence_paths = set(claim.get("structured_evidence_paths", []))
        visual_paths = set(claim.get("visual_evidence_paths", []))
        literature_paths = set(claim.get("literature_evidence_paths", []))
        citation_ids = list(dict.fromkeys(claim.get("citation_ids", [])))
        artifact_id = claim.get("artifact_id")
        evidence = [
            item
            for item in structured
            if item["artifact_id"] == artifact_id or item["path"] in evidence_paths
        ]
        visual_evidence = (
            [item for item in visual if item["path"] in visual_paths] if visual_paths else visual
        )
        literature_evidence = [item for item in literature if item["path"] in literature_paths]
        bound_claims.append(
            {
                "claim_id": claim["claim_id"],
                "claim_text": claim["text"],
                "structured_evidence": evidence,
                "visual_evidence": visual_evidence,
                "literature_evidence": literature_evidence,
                "citation_ids": citation_ids,
            }
        )
    if not bound_claims:
        bound_claims.append(
            {
                "claim_id": "processing_provenance",
                "claim_text": "当前 Run 的处理与分析产物具有 SHA-256 可追溯性。",
                "structured_evidence": structured,
                "visual_evidence": visual,
                "literature_evidence": [],
                "citation_ids": [],
            }
        )
    return {"claims": bound_claims}


def _markdown_report(
    title: str,
    paradigm: ParadigmConfig,
    version_id: str,
    reviews: list[Any],
    versions: list[Any],
    artifacts: list[Any],
    bindings: dict[str, Any],
    claims: list[dict[str, Any]] | None = None,
    narrative: str | None = None,
    literature_section: str | None = None,
    superseded_artifacts: list[str] | None = None,
) -> str:
    approved = sum(item.status == "approved" for item in reviews)
    result_lines = "\n".join(f"- [{item['claim_id']}] {item['text']}" for item in claims or [])
    if not result_lines:
        result_lines = "- 尚无可安全提取的结构化数值结论；请查看结果 JSON/CSV。"
    narrative_section = (
        "\n## 模型辅助综合叙述\n\n"
        + narrative.strip()
        + "\n\n> 此叙述只对当前 Run 与当前范式配置有效；被取代的中间产物见下节。\n"
        if narrative
        else ""
    )
    # This deterministic section is a bounded evidence and audit channel. It is
    # always appended when RAG artifacts exist so
    # a model-written section cannot accidentally hide timeout/not-ready/budget
    # failure reasons. Only report-safe, cited excerpts are rendered here.
    literature_evidence_section = (
        "\n## RAG 文献证据与检索审计\n\n" + literature_section.strip() + "\n"
        if literature_section
        else ""
    )
    superseded_section = (
        "\n## 已取代的中间产物\n\n"
        + "\n".join(f"- `{path}`" for path in superseded_artifacts)
        + "\n"
        if superseded_artifacts
        else ""
    )
    rag_addition = (
        "\n> 本报告额外包含确定性的 RAG 文献证据与检索审计部分；"
        "文献证据仅用于专业背景、机制与方法学解释，不替代当前 Run 的 ERP/TFR 数值事实。"
        "其中只展示限长且带 citation 的报告安全摘录，并保留状态与限制。\n"
        if literature_section
        else ""
    )
    return f"""# {title}

## 证据范围

- 最终数据版本：`{version_id}`
- EEG 范式：{paradigm.name}（`{paradigm.paradigm_id}`）
- 范式配置哈希：`{paradigm.config_hash}`
- 数据版本数：{len(versions)}
- 已批准科学审阅：{approved}
- 可追溯产物：{len(artifacts)}
- 推断范围：单被试、试次内探索；不能推广至群体。

## 处理与分析

本报告只引用当前 Run 的结构化结果、派生 SET/FDT 和视觉证据。详细数值见 JSON/CSV，
处理参数与审阅决定见版本链和 Review 记录，图片见 PNG 产物。
{rag_addition}

## 结构化结果摘要

{result_lines}
{narrative_section}
{literature_evidence_section}
{superseded_section}

## 证据绑定

`report_bindings.json` 共绑定 {len(bindings["claims"])} 组结论。PDF 不可用。
"""


def _literature_report_section(
    context: ToolContext,
    artifacts: list[Any],
    *,
    steps: list[Any] | None = None,
) -> str:
    """Render bounded RAG excerpts and deterministic audit into ``report.md``.

    Only explicitly projected, cited excerpts are eligible. Raw passages and
    assertion wording remain excluded, preserving the raw/report-safe boundary.
    """

    retrieval_artifacts = [
        item
        for item in artifacts
        if Path(item.relative_path).name.startswith("rag_evidence_")
        and item.relative_path.endswith(".json")
    ]
    claim_check_artifacts = [
        item
        for item in artifacts
        if Path(item.relative_path).name.startswith("rag_claim_check_")
        and item.relative_path.endswith(".json")
    ]
    has_unpersisted_rag_failure = any(
        getattr(getattr(step, "plan", None), "tool_name", None) in {"rag_retrieve", "verify_claim"}
        and getattr(step, "observation", None) is not None
        and getattr(step.observation, "status", None) is not ObservationStatus.SUCCESS
        for step in steps or []
    )
    if not retrieval_artifacts and not claim_check_artifacts and not has_unpersisted_rag_failure:
        return ""

    status_rows: list[str] = []
    evidence_rows: list[str] = []
    citation_rows: list[str] = []
    verification_rows: list[str] = []
    warning_rows: list[str] = []
    seen_citations: set[str] = set()
    seen_evidence_citations: set[str] = set()
    artifact_step_ids = {
        str(item.created_by_step)
        for item in [*retrieval_artifacts, *claim_check_artifacts]
        if getattr(item, "created_by_step", None)
    }

    # Outer executor failures can happen before a RAG adapter has a chance to
    # publish its normal failure artifact. Keep those failures report-visible
    # from the persisted Agent step itself.
    for step in steps or []:
        tool_name = getattr(getattr(step, "plan", None), "tool_name", None)
        observation = getattr(step, "observation", None)
        step_id = str(getattr(step, "step_id", ""))
        if (
            tool_name not in {"rag_retrieve", "verify_claim"}
            or observation is None
            or getattr(observation, "status", None) is ObservationStatus.SUCCESS
            or step_id in artifact_step_ids
        ):
            continue
        error_code = str(getattr(observation, "error_code", None) or "rag_tool_error")
        message = str(getattr(observation, "message", None) or "RAG tool execution failed")
        status_rows.append(
            f"- `{step_id}`：tool={tool_name}，status=executor_error，error_code={error_code}"
        )

        warning_rows.append(f"- {tool_name} executor failure: {message}")

    for artifact in retrieval_artifacts:
        path = context.workspace.resolve_relative(context.run_id, artifact.relative_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue

        status = str(payload.get("status") or "unknown")
        route = str(payload.get("route") or "unknown")
        query = str(payload.get("query") or "").strip().replace("\n", " ")
        query = query if len(query) <= 300 else query[:299] + "…"
        citations = payload.get("citations", [])
        condition_match = payload.get("condition_match", {})
        overall = (
            str(condition_match.get("overall") or "not_assessed")
            if isinstance(condition_match, dict)
            else "not_assessed"
        )
        status_rows.append(
            f"- `{Path(artifact.relative_path).name}`：status={status}，route={route}，"
            f"condition_match={overall}，query={query or '未记录'}"
        )

        valid_citation_ids = (
            {
                str(item.get("citation_id"))
                for item in citations
                if isinstance(item, dict) and item.get("citation_id")
            }
            if isinstance(citations, list)
            else set()
        )
        excerpts = payload.get("evidence_excerpts", [])
        if isinstance(excerpts, list):
            for excerpt in excerpts:
                if len(evidence_rows) == 3:
                    break
                if not isinstance(excerpt, dict):
                    continue
                raw_citation_id = str(excerpt.get("citation_id") or "").strip()
                safe_citation_id = _report_safe_text(raw_citation_id, limit=100)
                text = _report_safe_text(excerpt.get("excerpt"), limit=700)
                if (
                    not raw_citation_id
                    or raw_citation_id not in valid_citation_ids
                    or raw_citation_id in seen_evidence_citations
                    or not text
                ):
                    continue
                seen_evidence_citations.add(raw_citation_id)
                title = _report_safe_text(excerpt.get("title"), limit=300) or "未命名文献"
                section_title = _report_safe_text(excerpt.get("section_title"), limit=200)
                locator = _report_safe_text(excerpt.get("locator"), limit=200)
                role = _report_safe_text(excerpt.get("evidence_role"), limit=80)
                location_bits = []
                if section_title:
                    location_bits.append(f"章节：{section_title}")
                if locator:
                    location_bits.append(f"位置：{locator}")
                if role:
                    location_bits.append(f"证据角色：{role}")
                row = f"**{len(evidence_rows) + 1}. {title}** `[{safe_citation_id}]`\n\n> {text}"
                if location_bits:
                    row += "\n\n来源位置：" + "；".join(location_bits)
                evidence_rows.append(row)

        if isinstance(citations, list):
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                citation_id = citation.get("citation_id")
                if not isinstance(citation_id, str) or not citation_id:
                    continue
                if citation_id in seen_citations:
                    continue
                seen_citations.add(citation_id)
                title = str(citation.get("title") or "Untitled source").strip()
                locator = str(citation.get("locator") or "").strip()
                doi = str(citation.get("doi") or "").strip()
                source_bits = [locator, f"DOI: {doi}" if doi else ""]
                suffix = (
                    " — " + "; ".join(bit for bit in source_bits if bit) if any(source_bits) else ""
                )
                citation_rows.append(f"- [{citation_id}] {title}{suffix}")

        warnings = payload.get("warnings", [])
        degraded = payload.get("degraded_components", [])
        if isinstance(warnings, list):
            warning_rows.extend(f"- {item!s}" for item in warnings if str(item).strip())
        if isinstance(degraded, list) and degraded:
            warning_rows.append("- degraded components: " + ", ".join(map(str, degraded)))
        if isinstance(condition_match, dict):
            details = condition_match.get("details", [])
            if isinstance(details, list):
                warning_rows.extend(
                    f"- condition match: {item!s}" for item in details if str(item).strip()
                )

    for artifact in claim_check_artifacts:
        path = context.workspace.resolve_relative(context.run_id, artifact.relative_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        claim = str(payload.get("claim") or "").strip()
        status = str(payload.get("status") or "unknown")
        revision = str(payload.get("recommended_revision") or "").strip()
        row = f"- claim={claim or '未记录'}；status={status}"
        if revision:
            row += f"；建议修订：{revision}"
        verification_rows.append(row)
        claim_warnings = payload.get("warnings", [])
        if isinstance(claim_warnings, list):
            warning_rows.extend(
                f"- claim verification: {item!s}" for item in claim_warnings if str(item).strip()
            )
        guardrail = str(payload.get("guardrail") or "").strip()
        if guardrail in {"call_budget_exhausted", "rag_failure_non_blocking"}:
            warning_rows.append(f"- claim verification guardrail: {guardrail}")
        citations = payload.get("citations", [])
        if isinstance(citations, list):
            for citation in citations:
                if not isinstance(citation, dict):
                    continue
                citation_id = citation.get("citation_id")
                if (
                    not isinstance(citation_id, str)
                    or not citation_id
                    or citation_id in seen_citations
                ):
                    continue
                seen_citations.add(citation_id)
                title = str(citation.get("title") or "Untitled source").strip()
                locator = str(citation.get("locator") or "").strip()
                doi = str(citation.get("doi") or "").strip()
                source_bits = [locator, f"DOI: {doi}" if doi else ""]
                suffix = (
                    " — " + "; ".join(bit for bit in source_bits if bit) if any(source_bits) else ""
                )
                citation_rows.append(f"- [{citation_id}] {title}{suffix}")

    if not any((status_rows, evidence_rows, citation_rows, verification_rows, warning_rows)):
        return ""

    lines = [
        "以下内容为限长、可追溯的文献证据摘录，用于背景、机制和方法学解释；"
        "不替代当前 Run 的行为、ERP 或 TFR 数值结果。",
        "",
        "- RAG 失败、超时、not_ready 或调用预算耗尽不会使报告生成失败，但必须在此保留原因。",
        "- ERP/TFR 的数值、显著性和方向仍以当前 Run 的结构化 artifact 为准。",
        "",
    ]
    if evidence_rows:
        lines.extend(["### 文献证据摘要", "", *evidence_rows, ""])
    if status_rows:
        lines.extend(["### RAG 检索状态", "", *status_rows, ""])
    if verification_rows:
        lines.extend(["### 关键解释校验", "", *verification_rows, ""])
    if warning_rows:
        lines.extend(["### RAG 失败、降级与限制", "", *list(dict.fromkeys(warning_rows)), ""])
    if citation_rows:
        lines.extend(["### 可追溯引用", "", *citation_rows])
    return "\n".join(lines).strip()


def _report_safe_text(value: Any, *, limit: int) -> str:
    """Normalize and escape untrusted RAG text before Markdown rendering."""

    text = " ".join(str(value or "").split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    text = html.escape(text, quote=False)
    for marker in ("\\", "`", "*", "_", "[", "]"):
        text = text.replace(marker, "\\" + marker)
    return text


def _citation_ids_from_artifacts(
    context: ToolContext,
    relative_paths: list[str],
) -> set[str]:
    citation_ids: set[str] = set()
    for relative_path in relative_paths:
        path = context.workspace.resolve_relative(context.run_id, relative_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        citations = payload.get("citations", [])
        if not isinstance(citations, list):
            continue
        for citation in citations:
            if isinstance(citation, dict) and isinstance(citation.get("citation_id"), str):
                citation_ids.add(citation["citation_id"])
    return citation_ids


def _load_narrative_evidence(
    context: ToolContext,
    artifacts: list[Any],
    report_path: str | None,
    result_path: str | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    if report_path is None and result_path is None:
        return None, []
    if report_path is None or result_path is None:
        raise WorkspaceError("Narrative report and result paths must be supplied together")
    artifact_by_path = {item.relative_path: item for item in artifacts}
    report_artifact = artifact_by_path.get(report_path)
    result_artifact = artifact_by_path.get(result_path)
    if report_artifact is None or report_artifact.artifact_type != "md":
        raise WorkspaceError("Narrative report must be a Markdown artifact from the current run")
    if result_artifact is None or result_artifact.artifact_type != "json":
        raise WorkspaceError("Narrative result must be a JSON artifact from the current run")
    report_file = context.workspace.resolve_relative(context.run_id, report_path)
    result_file = context.workspace.resolve_relative(context.run_id, result_path)
    narrative = report_file.read_text(encoding="utf-8")
    try:
        payload = json.loads(result_file.read_text(encoding="utf-8"))
        raw_claims = payload["claims"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise WorkspaceError("Narrative result does not contain valid claim bindings") from exc
    if not isinstance(raw_claims, list):
        raise WorkspaceError("Narrative claim bindings must be a list")
    claims: list[dict[str, Any]] = []
    known_paths = set(artifact_by_path)
    known_literature_paths = {
        item.relative_path
        for item in artifacts
        if item.artifact_type == "rag_evidence"
        or Path(item.relative_path).name.startswith(("rag_evidence_", "rag_claim_check_"))
    }
    for index, raw in enumerate(raw_claims, start=1):
        if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
            raise WorkspaceError("Narrative claim is malformed")
        structured_paths = raw.get("structured_evidence_paths", [])
        visual_paths = raw.get("visual_evidence_paths", [])
        literature_paths = raw.get("literature_evidence_paths", [])
        citation_ids = raw.get("citation_ids", [])
        if not all(
            isinstance(value, list)
            for value in (structured_paths, visual_paths, literature_paths, citation_ids)
        ):
            raise WorkspaceError("Narrative evidence paths must be lists")
        if not all(
            isinstance(value, str)
            for value in [*structured_paths, *visual_paths, *literature_paths, *citation_ids]
        ):
            raise WorkspaceError("Narrative evidence paths and citation IDs must be strings")
        referenced = {*structured_paths, *visual_paths, *literature_paths}
        if not referenced:
            # A limitation claim such as “ERP was not executed” still needs a
            # run-local audit anchor.  Bind it to the epoch execution result,
            # which proves the last completed stage without inventing an ERP/TFR
            # result.  Claims with unknown paths remain hard failures.
            fallback = next(
                (path for path in sorted(known_paths) if path.endswith("epoch_apply_result.json")),
                None,
            )
            if fallback is None:
                raise WorkspaceError("Narrative claim references missing or cross-run evidence")
            structured_paths = [fallback]
            referenced = {fallback}
        if not referenced <= known_paths:
            raise WorkspaceError("Narrative claim references missing or cross-run evidence")
        if not set(literature_paths) <= known_literature_paths:
            raise WorkspaceError(
                "Literature evidence must reference current-Run RAG evidence artifacts"
            )
        if citation_ids and not literature_paths:
            raise WorkspaceError("Citation IDs require a current-Run RAG evidence artifact")
        available_citation_ids = _citation_ids_from_artifacts(context, literature_paths)
        if not set(citation_ids) <= available_citation_ids:
            raise WorkspaceError(
                "Narrative claim contains citation IDs absent from referenced RAG artifacts"
            )
        claims.append(
            {
                "claim_id": f"narrative_claim_{index}",
                "text": raw["text"],
                "structured_evidence_paths": structured_paths,
                "visual_evidence_paths": visual_paths,
                "literature_evidence_paths": literature_paths,
                "citation_ids": list(dict.fromkeys(citation_ids)),
            }
        )
    return narrative, claims
