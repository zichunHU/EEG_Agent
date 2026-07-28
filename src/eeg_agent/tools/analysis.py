"""Behavioral, ERP, TFR, statistics, and final bundle tools."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import matplotlib
import mne as mne  # type: ignore[import-untyped]
import numpy as np
from pydantic import BaseModel, Field

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.domain import ArtifactReference, PermissionLevel, ToolSpec
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput
from .matlab import MatlabRunner
from .staged import _register_visuals, _run_action_publish_evidence

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CONDITIONS = {
    "21": "correct_ui",
    "22": "semantic_error",
    "23": "attribute_error",
    "24": "structure_error",
    "25": "missing_information",
}
ERP_COMPONENTS = {
    "P1": ((0.090, 0.130), ["O1", "Oz", "O2"]),
    "N1": ((0.150, 0.200), ["O1", "Oz", "O2", "P7", "P8"]),
    "P2": ((0.180, 0.250), ["Fz", "FC1", "FC2", "Cz"]),
    "N2": ((0.250, 0.350), ["Fz", "FC1", "FC2", "Cz"]),
    "N400": ((0.350, 0.500), ["Cz", "CP1", "CP2", "Pz"]),
    "P3b_LPC": ((0.500, 0.800), ["Pz", "CP1", "CP2", "Cz", "P3", "P4"]),
    "late_occipital": ((0.300, 0.600), ["O1", "Oz", "O2"]),
}


class AnalysisArtifactsOutput(BaseModel):
    result: dict[str, Any]
    artifacts: list[ArtifactReference]


class BehaviorInput(ToolInput):
    path: str
    ui_events: list[str] = Field(default_factory=lambda: list(CONDITIONS))
    correct_response: str = "201"
    incorrect_response: str = "202"
    bootstrap_iterations: int = Field(default=2_000, ge=100, le=20_000)
    random_seed: int = 20260604


class AnalyzeBehaviorTool:
    input_model = BehaviorInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="analyze_behavior",
        description="Pair UI events with the first subsequent correctness response and analyze RT.",
        input_schema=BehaviorInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=600,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = BehaviorInput.model_validate(tool_input)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        rows = await asyncio.to_thread(_behavior_rows, source, request)
        result = _behavior_summary(rows, request)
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
    bootstrap_iterations: int = Field(default=2_000, ge=100, le=20_000)
    permutation_iterations: int = Field(default=5_000, ge=100, le=50_000)
    random_seed: int = 20260604


class AnalyzeErpWorkbenchTool:
    input_model = ErpWorkbenchInput
    output_model = AnalysisArtifactsOutput
    spec = ToolSpec(
        name="analyze_erp",
        description=(
            "Analyze predefined UI conditions, ERP ROI/windows, topographies, effect sizes, "
            "bootstrap intervals and exploratory within-subject permutations."
        ),
        input_schema=ErpWorkbenchInput.model_json_schema(),
        output_schema=AnalysisArtifactsOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=1800,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = ErpWorkbenchInput.model_validate(tool_input)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        staging = context.workspace.staging_path(context.run_id, f"erp-{uuid4().hex[:12]}")
        await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=False)
        result, rows = await asyncio.to_thread(_analyze_erp, source, request, staging)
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
    channels: list[str] = Field(default_factory=lambda: ["Fz", "Pz", "Oz"])
    event_types: list[str] = Field(default_factory=lambda: list(CONDITIONS))
    frequency_hz: list[float] = Field(default_factory=lambda: [3.0, 30.0])
    baseline_ms: list[float] = Field(default_factory=lambda: [-500.0, -100.0])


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

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = TfrInput.model_validate(tool_input)
        config = request.model_dump()
        config["path"] = str(context.workspace.resolve_relative(context.run_id, request.path))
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

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> AnalysisArtifactsOutput:
        request = AssembleBundleInput.model_validate(tool_input)
        version = await context.repository.get_dataset_version(request.dataset_version_id)
        if version.run_id != context.run_id:
            raise WorkspaceError("Dataset version does not belong to this run")
        artifacts = await context.repository.list_artifacts(context.run_id)
        artifact_paths = {item.relative_path for item in artifacts}
        unknown_superseded = set(request.superseded_artifact_paths) - artifact_paths
        if unknown_superseded:
            raise WorkspaceError(
                f"Superseded artifacts are not in the current run: {sorted(unknown_superseded)}"
            )
        reviews = await context.repository.list_reviews(context.run_id)
        versions = await context.repository.list_dataset_versions(context.run_id)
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
        claims = [*_structured_claims(context, artifacts), *narrative_claims]
        bindings = _report_bindings(artifacts, claims)
        report = _markdown_report(
            request.title,
            version.version_id,
            reviews,
            versions,
            artifacts,
            bindings,
            claims,
            narrative,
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
        return AnalysisArtifactsOutput(
            result={
                "dataset_version_id": version.version_id,
                "report": "artifacts/report.md",
                "bindings": "artifacts/report_bindings.json",
                "manifest": "artifacts/manifest.json",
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


def _normalize_event(value: str) -> str:
    text = value.strip()
    if text.startswith("Stimulus/"):
        text = text.split("/", 1)[1]
    if text.startswith("S"):
        text = text[1:]
    return text.strip()


def _behavior_rows(source: Path, request: BehaviorInput) -> list[dict[str, Any]]:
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
    ui = set(request.ui_events)
    responses = {request.correct_response, request.incorrect_response}
    rows: list[dict[str, Any]] = []
    for index, (onset, code) in enumerate(events):
        if code not in ui:
            continue
        response: tuple[float, str] | None = None
        for next_onset, next_code in events[index + 1 :]:
            if next_code in ui or next_code.casefold() == "boundary":
                break
            if next_code in responses:
                response = (next_onset, next_code)
                break
        rows.append(
            {
                "condition_code": code,
                "condition": CONDITIONS.get(code, f"event_{code}"),
                "latency_s": onset,
                "response": response[1] if response else None,
                "correct": bool(response and response[1] == request.correct_response),
                "rt_ms": ((response[0] - onset) * 1_000 if response is not None else None),
                "exclusion_reason": (
                    None if response is not None else "missing_response_before_next_ui_or_boundary"
                ),
            }
        )
    return rows


def _behavior_summary(rows: list[dict[str, Any]], request: BehaviorInput) -> dict[str, Any]:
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
            "errors": int(sum(item["response"] == request.incorrect_response for item in items)),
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
    request: ErpWorkbenchInput,
    staging: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    epochs = mne.read_epochs_eeglab(source, verbose="ERROR")
    condition_epochs: dict[str, Any] = {}
    for code, name in CONDITIONS.items():
        matches = [key for key in epochs.event_id if _normalize_event(key) == code]
        if matches:
            condition_epochs[name] = epochs[matches]
    if "correct_ui" not in condition_epochs:
        raise WorkspaceError("ERP epochs do not contain confirmed correct UI events")
    errors = [selected for name, selected in condition_epochs.items() if name != "correct_ui"]
    if errors:
        condition_epochs["all_errors"] = mne.concatenate_epochs(errors)
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(request.random_seed)
    p_values: list[float] = []
    p_row_indices: list[int] = []
    for component, (window, roi) in ERP_COMPONENTS.items():
        available = [channel for channel in roi if channel in epochs.ch_names]
        if not available:
            continue
        trial_values: dict[str, np.ndarray[Any, Any]] = {}
        for condition, selected in condition_epochs.items():
            data = selected.copy().pick(available).get_data(tmin=window[0], tmax=window[1])
            trial_values[condition] = data.mean(axis=(1, 2)) * 1e6
        reference = trial_values["correct_ui"]
        for condition, values in trial_values.items():
            if condition == "correct_ui":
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
                    for _ in range(request.bootstrap_iterations)
                ]
            )
            combined = np.concatenate([values, reference])
            observed = abs(diff)
            exceed = 0
            for _ in range(request.permutation_iterations):
                permuted = rng.permutation(combined)
                delta = abs(np.mean(permuted[: len(values)]) - np.mean(permuted[len(values) :]))
                exceed += delta >= observed
            permutation_p = (exceed + 1) / (request.permutation_iterations + 1)
            row: dict[str, Any] = {
                "component": component,
                "condition": condition,
                "reference": "correct_ui",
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
    _plot_erps(condition_epochs, staging / "erp_conditions.png")
    _plot_difference(condition_epochs, staging / "erp_differences.png")
    _plot_topographies(condition_epochs, staging / "erp_topographies.png")
    return {
        "conditions": {name: len(selected) for name, selected in condition_epochs.items()},
        "components": rows,
        "bootstrap_iterations": request.bootstrap_iterations,
        "permutation_iterations": request.permutation_iterations,
        "random_seed": request.random_seed,
        "inference_scope": "within-subject exploratory; not population inference",
    }, rows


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


def _plot_erps(conditions: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for axis, channel in zip(axes, ["Fz", "Pz", "Oz"], strict=True):
        for name, epochs in conditions.items():
            if channel not in epochs.ch_names:
                continue
            evoked = epochs.average().copy().pick([channel])
            axis.plot(evoked.times * 1_000, evoked.data[0] * 1e6, label=name)
        axis.axvline(0, color="black", linewidth=0.7)
        axis.set_ylabel(f"{channel} (µV)")
        axis.legend(fontsize=7, ncol=3)
    axes[-1].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_difference(conditions: dict[str, Any], path: Path) -> None:
    reference = conditions["correct_ui"].average()
    fig, axis = plt.subplots(figsize=(11, 5))
    for name, epochs in conditions.items():
        if name == "correct_ui" or "Pz" not in epochs.ch_names:
            continue
        difference = (
            mne.combine_evoked([epochs.average(), reference], weights=[1, -1]).copy().pick(["Pz"])
        )
        axis.plot(difference.times * 1_000, difference.data[0] * 1e6, label=name)
    axis.axvline(0, color="black", linewidth=0.7)
    axis.set(xlabel="Time (ms)", ylabel="Difference at Pz (µV)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_topographies(conditions: dict[str, Any], path: Path) -> None:
    reference = conditions["correct_ui"].average()
    times = [0.11, 0.175, 0.3, 0.425, 0.65]
    fig, axes = plt.subplots(
        max(1, len(conditions) - 1), len(times), figsize=(15, 3 * max(1, len(conditions) - 1))
    )
    axes_array = np.atleast_2d(axes)
    row = 0
    for name, epochs in conditions.items():
        if name == "correct_ui":
            continue
        difference = mne.combine_evoked([epochs.average(), reference], weights=[1, -1])
        for column, time in enumerate(times):
            difference.plot_topomap(
                times=time,
                axes=axes_array[row, column],
                show=False,
                colorbar=False,
            )
            axes_array[row, column].set_title(f"{name}\n{time * 1000:.0f} ms")
        row += 1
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
    normalized = [
        ArtifactPublication(
            entry.source,
            f"{prefix}_{token}_{entry.name}" if prefix else entry.name,
            entry.artifact_type,
            entry.description,
        )
        for entry in entries
    ]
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
            text = f"行为分析包含 {payload.get('total_trials', '未知')} 个可识别 UI 试次。"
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


def _report_bindings(
    artifacts: list[Any],
    claims: list[dict[str, Any]] | None = None,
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
    bound_claims = []
    for claim in claims or []:
        evidence_paths = set(claim.get("structured_evidence_paths", []))
        visual_paths = set(claim.get("visual_evidence_paths", []))
        artifact_id = claim.get("artifact_id")
        evidence = [
            item
            for item in structured
            if item["artifact_id"] == artifact_id or item["path"] in evidence_paths
        ]
        visual_evidence = (
            [item for item in visual if item["path"] in visual_paths]
            if visual_paths
            else visual
        )
        bound_claims.append(
            {
                "claim_id": claim["claim_id"],
                "claim_text": claim["text"],
                "structured_evidence": evidence,
                "visual_evidence": visual_evidence,
            }
        )
    if not bound_claims:
        bound_claims.append(
            {
                "claim_id": "processing_provenance",
                "claim_text": "当前 Run 的处理与分析产物具有 SHA-256 可追溯性。",
                "structured_evidence": structured,
                "visual_evidence": visual,
            }
        )
    return {"claims": bound_claims}


def _markdown_report(
    title: str,
    version_id: str,
    reviews: list[Any],
    versions: list[Any],
    artifacts: list[Any],
    bindings: dict[str, Any],
    claims: list[dict[str, Any]] | None = None,
    narrative: str | None = None,
    superseded_artifacts: list[str] | None = None,
) -> str:
    approved = sum(item.status == "approved" for item in reviews)
    result_lines = "\n".join(f"- [{item['claim_id']}] {item['text']}" for item in claims or [])
    if not result_lines:
        result_lines = "- 尚无可安全提取的结构化数值结论；请查看结果 JSON/CSV。"
    narrative_section = (
        "\n## Qwen 多模态综合叙述\n\n"
        + narrative.strip()
        + "\n\n> 此叙述及其绑定结果取代早期未完成的 "
        "`sub03_eeg_analysis_report.md` 草稿。\n"
        if narrative
        else ""
    )
    superseded_section = (
        "\n## 已取代的中间产物\n\n"
        + "\n".join(f"- `{path}`" for path in superseded_artifacts)
        + "\n"
        if superseded_artifacts
        else ""
    )
    return f"""# {title}

## 证据范围

- 最终数据版本：`{version_id}`
- 数据版本数：{len(versions)}
- 已批准科学审阅：{approved}
- 可追溯产物：{len(artifacts)}
- 推断范围：单被试、试次内探索；不能推广至群体。

## 处理与分析

本报告只引用当前 Run 的结构化结果、派生 SET/FDT 和视觉证据。详细数值见 JSON/CSV，
处理参数与审阅决定见版本链和 Review 记录，图片见 PNG 产物。

## 结构化结果摘要

{result_lines}
{narrative_section}
{superseded_section}

## 证据绑定

`report_bindings.json` 共绑定 {len(bindings["claims"])} 组结论。PDF 不可用。
"""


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
    for index, raw in enumerate(raw_claims, start=1):
        if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
            raise WorkspaceError("Narrative claim is malformed")
        structured_paths = raw.get("structured_evidence_paths", [])
        visual_paths = raw.get("visual_evidence_paths", [])
        if not isinstance(structured_paths, list) or not isinstance(visual_paths, list):
            raise WorkspaceError("Narrative evidence paths must be lists")
        referenced = {*structured_paths, *visual_paths}
        if not referenced or not referenced <= known_paths:
            raise WorkspaceError("Narrative claim references missing or cross-run evidence")
        claims.append(
            {
                "claim_id": f"qwen_claim_{index}",
                "text": raw["text"],
                "structured_evidence_paths": structured_paths,
                "visual_evidence_paths": visual_paths,
            }
        )
    return narrative, claims
