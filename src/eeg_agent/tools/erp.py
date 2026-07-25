"""Real, event-locked ERP analysis executed inside a run workspace."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import matplotlib
import mne  # type: ignore[import-untyped]
import numpy as np
from pydantic import BaseModel, Field, model_validator

from eeg_agent.domain import Artifact, PermissionLevel, ToolSpec
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput

matplotlib.use("Agg")
from matplotlib import pyplot as plt


class ErpAnalysisInput(ToolInput):
    """Validated, bounded parameters for a reproducible ERP average."""

    path: str = Field(min_length=1, max_length=500)
    event_type: str | None = Field(default=None, min_length=1, max_length=200)
    channel: str | None = Field(default=None, min_length=1, max_length=100)
    component: str = Field(default="ERP dominant peak", min_length=1, max_length=200)
    epoch_start_seconds: float = Field(default=-0.2, ge=-2, le=0)
    epoch_end_seconds: float = Field(default=0.8, gt=0, le=3)
    baseline_start_seconds: float = Field(default=-0.2, ge=-2, le=0)
    baseline_end_seconds: float = Field(default=0, ge=-1, le=1)
    peak_start_seconds: float = Field(default=0.25, ge=-2, le=3)
    peak_end_seconds: float = Field(default=0.5, ge=-2, le=3)

    @model_validator(mode="after")
    def validate_windows(self) -> ErpAnalysisInput:
        if self.epoch_end_seconds <= self.epoch_start_seconds:
            raise ValueError("epoch_end_seconds must be greater than epoch_start_seconds")
        if not (
            self.epoch_start_seconds
            <= self.baseline_start_seconds
            < self.baseline_end_seconds
            <= self.epoch_end_seconds
        ):
            raise ValueError("Baseline window must be inside the epoch window")
        if not (
            self.epoch_start_seconds
            <= self.peak_start_seconds
            < self.peak_end_seconds
            <= self.epoch_end_seconds
        ):
            raise ValueError("Peak window must be inside the epoch window")
        return self


class EventLatency(BaseModel):
    event_type: str
    event_code: int
    sample: int
    latency_seconds: float


class ErpArtifacts(BaseModel):
    result_json: str = "artifacts/erp_result.json"
    plot_png: str = "artifacts/erp_plot.png"
    report_markdown: str = "artifacts/erp_report.md"


class ErpAnalysisOutput(BaseModel):
    event_type: str
    event_code: int
    detected_events: int = Field(ge=1)
    accepted_epochs: int = Field(ge=1)
    rejected_epochs: int = Field(ge=0)
    event_latencies: list[EventLatency]
    epoch_window_ms: list[float]
    baseline_window_ms: list[float]
    component: str
    channel: str
    latency: float = Field(description="Dominant peak latency in milliseconds")
    amplitude: float = Field(description="Dominant peak amplitude in microvolts")
    confidence: str
    artifacts: ErpArtifacts = Field(default_factory=ErpArtifacts)


class ErpAnalysisTool:
    """Detect events, construct epochs, baseline-correct, average, and report a real ERP."""

    input_model: type[BaseModel] = ErpAnalysisInput
    output_model: type[BaseModel] = ErpAnalysisOutput
    spec = ToolSpec(
        name="analyze_erp",
        description=(
            "Compute an event-locked ERP from uploaded EEG markers using real epoching, "
            "baseline correction, averaging, and descriptive peak detection."
        ),
        input_schema=ErpAnalysisInput.model_json_schema(),
        output_schema=ErpAnalysisOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=300,
        max_result_size=100_000,
        required_skill="erp-analysis",
        required_successful_tool="inspect_eeg_dataset",
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = ErpAnalysisInput.model_validate(tool_input)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        if not source.is_file() or source.is_symlink():
            raise WorkspaceError("EEG dataset does not exist or is not a regular file")
        if source.suffix.lower() not in {".set", ".vhdr", ".edf", ".cnt", ".fif"}:
            raise WorkspaceError(
                "ERP analysis supports EEG files with readable event markers: "
                ".set, .vhdr, .edf, .cnt, or .fif"
            )

        targets = {
            "result": context.workspace.artifact_path(context.run_id, "erp_result.json"),
            "plot": context.workspace.artifact_path(context.run_id, "erp_plot.png"),
            "report": context.workspace.artifact_path(context.run_id, "erp_report.md"),
        }
        existing = [path.name for path in targets.values() if path.exists()]
        if existing:
            raise WorkspaceError(f"ERP artifacts already exist: {', '.join(existing)}")

        output, times_ms, waveform_uv = await asyncio.to_thread(
            self._compute,
            source,
            request,
        )
        created_paths: list[Path] = []
        try:
            await asyncio.to_thread(
                self._write_json,
                targets["result"],
                output.model_dump(mode="json"),
            )
            created_paths.append(targets["result"])
            await asyncio.to_thread(
                self._write_plot,
                targets["plot"],
                times_ms,
                waveform_uv,
                output,
            )
            created_paths.append(targets["plot"])
            await asyncio.to_thread(
                self._write_report,
                targets["report"],
                output,
            )
            created_paths.append(targets["report"])
            await self._register_artifacts(context, targets)
        except Exception:
            for path in created_paths:
                path.unlink(missing_ok=True)
            raise
        return output

    @classmethod
    def _compute(
        cls,
        source: Path,
        request: ErpAnalysisInput,
    ) -> tuple[
        ErpAnalysisOutput,
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ]:
        epochs, event_name, event_code, event_latencies = cls._epochs_from_source(source, request)
        if len(epochs) == 0:
            raise WorkspaceError("No valid epochs remain after event-locked segmentation")

        channel_name = cls._select_channel(epochs, request.channel)
        epochs = epochs.copy().pick([channel_name])
        epochs.apply_baseline(
            (request.baseline_start_seconds, request.baseline_end_seconds),
            verbose="ERROR",
        )
        evoked = epochs.average()
        times_ms = np.asarray(evoked.times * 1_000.0, dtype=np.float64)
        waveform_uv = np.asarray(evoked.data[0] * 1_000_000.0, dtype=np.float64)
        peak_mask = (evoked.times >= request.peak_start_seconds) & (
            evoked.times <= request.peak_end_seconds
        )
        if not peak_mask.any():
            raise WorkspaceError("Requested ERP peak window has no samples")
        peak_offsets = np.flatnonzero(peak_mask)
        peak_index = int(peak_offsets[np.argmax(np.abs(waveform_uv[peak_mask]))])
        detected_events = len(event_latencies)
        accepted_epochs = len(epochs)
        output = ErpAnalysisOutput(
            event_type=event_name,
            event_code=event_code,
            detected_events=detected_events,
            accepted_epochs=accepted_epochs,
            rejected_epochs=max(0, detected_events - accepted_epochs),
            event_latencies=event_latencies,
            epoch_window_ms=[
                request.epoch_start_seconds * 1_000,
                request.epoch_end_seconds * 1_000,
            ],
            baseline_window_ms=[
                request.baseline_start_seconds * 1_000,
                request.baseline_end_seconds * 1_000,
            ],
            component=request.component,
            channel=channel_name,
            latency=float(times_ms[peak_index]),
            amplitude=float(waveform_uv[peak_index]),
            confidence=(
                f"未进行统计置信度估计；此描述性峰值基于 {accepted_epochs} 个接受的 epoch。"
            ),
        )
        return output, times_ms, waveform_uv

    @classmethod
    def _epochs_from_source(
        cls,
        source: Path,
        request: ErpAnalysisInput,
    ) -> tuple[Any, str, int, list[EventLatency]]:
        try:
            raw = cls._read_raw(source)
        except Exception:
            return cls._epochs_from_eeglab_set(source, request)

        try:
            events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
        except Exception as exc:
            raw.close()
            raise WorkspaceError(f"Could not read event markers from {source.name}: {exc}") from exc
        if events.size == 0 or not event_id:
            raw.close()
            raise WorkspaceError("No event markers were found; ERP analysis was not executed")
        try:
            event_name, event_code = cls._select_event(event_id, events, request.event_type)
            selected_events = events[events[:, 2] == event_code]
            event_latencies = [
                EventLatency(
                    event_type=event_name,
                    event_code=event_code,
                    sample=int(event[0]),
                    latency_seconds=float(event[0] / raw.info["sfreq"]),
                )
                for event in selected_events
            ]
            epochs = mne.Epochs(
                raw,
                selected_events,
                event_id={event_name: event_code},
                tmin=request.epoch_start_seconds,
                tmax=request.epoch_end_seconds,
                baseline=None,
                preload=True,
                reject_by_annotation=True,
                verbose="ERROR",
            )
            return epochs, event_name, event_code, event_latencies
        finally:
            raw.close()

    @staticmethod
    def _read_raw(source: Path) -> Any:
        readers: dict[str, Any] = {
            ".set": mne.io.read_raw_eeglab,
            ".vhdr": mne.io.read_raw_brainvision,
            ".edf": mne.io.read_raw_edf,
            ".cnt": mne.io.read_raw_cnt,
            ".fif": mne.io.read_raw_fif,
        }
        reader = readers[source.suffix.lower()]
        return reader(source, preload=True, verbose="ERROR")

    @classmethod
    def _epochs_from_eeglab_set(
        cls,
        source: Path,
        request: ErpAnalysisInput,
    ) -> tuple[Any, str, int, list[EventLatency]]:
        if source.suffix.lower() != ".set":
            raise WorkspaceError(f"Could not open EEG source for ERP analysis: {source.name}")
        try:
            epochs = mne.read_epochs_eeglab(source, verbose="ERROR", preload=True)
        except Exception as exc:
            raise WorkspaceError(
                f"Could not read continuous data or epoched EEGLAB data from {source.name}: {exc}"
            ) from exc
        if request.epoch_start_seconds < epochs.tmin or request.epoch_end_seconds > epochs.tmax:
            raise WorkspaceError(
                "Pre-epoched SET does not cover the requested ERP epoch window; "
                "ERP was not executed"
            )
        event_name, event_code = cls._select_event(
            epochs.event_id, epochs.events, request.event_type
        )
        selected = (
            epochs[event_name]
            .copy()
            .crop(
                tmin=request.epoch_start_seconds,
                tmax=request.epoch_end_seconds,
            )
        )
        event_latencies = [
            EventLatency(
                event_type=event_name,
                event_code=event_code,
                sample=int(event[0]),
                latency_seconds=float(event[0] / selected.info["sfreq"]),
            )
            for event in selected.events
        ]
        return selected, event_name, event_code, event_latencies

    @staticmethod
    def _select_event(
        event_id: dict[str, int],
        events: np.ndarray[Any, np.dtype[np.int_]],
        requested: str | None,
    ) -> tuple[str, int]:
        by_folded_name = {name.casefold(): (name, code) for name, code in event_id.items()}
        if requested:
            match = by_folded_name.get(requested.casefold())
            if match is None:
                available = ", ".join(sorted(event_id))
                raise WorkspaceError(f"Unknown event type {requested!r}; available: {available}")
            return match
        counts = {
            name: int(np.count_nonzero(events[:, 2] == code)) for name, code in event_id.items()
        }
        candidates = [
            (count, name, code) for name, code in event_id.items() if (count := counts[name])
        ]
        if not candidates:
            raise WorkspaceError("No usable event markers were found for ERP analysis")
        count, name, code = sorted(candidates, key=lambda item: (-item[0], item[1]))[0]
        del count
        return name, code

    @staticmethod
    def _select_channel(epochs: Any, requested: str | None) -> str:
        by_folded_name = {name.casefold(): name for name in epochs.ch_names}
        if requested:
            match = by_folded_name.get(requested.casefold())
            if match is None:
                raise WorkspaceError(f"Unknown ERP channel {requested!r}")
            return str(match)
        for preferred in ("Pz", "Cz", "Fz"):
            match = by_folded_name.get(preferred.casefold())
            if match:
                return str(match)
        eeg_picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
        if len(eeg_picks):
            return str(epochs.ch_names[int(eeg_picks[0])])
        raise WorkspaceError("No EEG channel is available for ERP averaging")

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        ErpAnalysisTool._atomic_write(
            path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )

    @staticmethod
    def _write_report(path: Path, result: ErpAnalysisOutput) -> None:
        report = "\n".join(
            [
                "# ERP 分析结果",
                "",
                "## 执行记录",
                f"- 事件类型：`{result.event_type}`（编码 {result.event_code}）",
                f"- 检测事件：{result.detected_events}；接受 epoch：{result.accepted_epochs}；"
                f"剔除：{result.rejected_epochs}",
                f"- Epoch：{result.epoch_window_ms[0]:g}–{result.epoch_window_ms[1]:g} ms；"
                f"基线：{result.baseline_window_ms[0]:g}–{result.baseline_window_ms[1]:g} ms",
                "",
                "## 描述性峰值",
                f"- 成分标签：{result.component}",
                f"- 通道：{result.channel}",
                f"- 潜伏期：{result.latency:.2f} ms",
                f"- 最大绝对幅值：{result.amplitude:.3f} μV",
                "",
                "## 限制",
                f"- {result.confidence}",
                "- 该结果是事件锁定平均与描述性峰值，未进行显著性检验、源定位或临床解释。",
            ]
        )
        ErpAnalysisTool._atomic_write(path, report + "\n")

    @staticmethod
    def _write_plot(
        path: Path,
        times_ms: np.ndarray[Any, np.dtype[np.float64]],
        waveform_uv: np.ndarray[Any, np.dtype[np.float64]],
        result: ErpAnalysisOutput,
    ) -> None:
        temp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.png")
        figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        try:
            axis.plot(times_ms, waveform_uv, color="#4f46e5", linewidth=1.6)
            axis.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
            axis.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
            axis.scatter([result.latency], [result.amplitude], color="#dc2626", zorder=3)
            axis.annotate(
                f"{result.latency:.1f} ms\n{result.amplitude:.2f} μV",
                xy=(result.latency, result.amplitude),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=9,
            )
            axis.set_title(f"ERP average · {result.event_type} · {result.channel}")
            axis.set_xlabel("Time (ms)")
            axis.set_ylabel("Amplitude (μV)")
            axis.grid(alpha=0.2)
            figure.savefig(temp, dpi=160, format="png")
            temp.replace(path)
        finally:
            plt.close(figure)
            temp.unlink(missing_ok=True)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temp.write_text(content, encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    async def _register_artifacts(context: ToolContext, targets: dict[str, Path]) -> None:
        descriptions = {
            "result": "Real ERP analysis result with event, epoch, baseline, and peak metadata",
            "plot": "Real ERP average waveform plot",
            "report": "Factual ERP execution report",
        }
        for key, path in targets.items():
            payload = await asyncio.to_thread(path.read_bytes)
            artifact = Artifact(
                artifact_id=f"artifact_{uuid4().hex}",
                run_id=context.run_id,
                artifact_type=path.suffix.lstrip("."),
                relative_path=f"artifacts/{path.name}",
                created_by_step=context.step_id,
                description=descriptions[key],
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                created_at=utc_now(),
            )
            await context.repository.add_artifact(artifact)
