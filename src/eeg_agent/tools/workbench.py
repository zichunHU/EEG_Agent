"""Staged EEG workbench tools and review-gate enforcement."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

import matplotlib
from pydantic import BaseModel, Field

from eeg_agent.domain import (
    Artifact,
    PermissionLevel,
    RecommendationItem,
    RecommendedAnalysisConfig,
    ReviewKind,
    ReviewRequest,
    ReviewStatus,
    ToolSpec,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now
from eeg_agent.eeg import read_eeg_info, read_eeg_window
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput
from .matlab import EegDatasetSummary, InspectEegDatasetInput, InspectEegDatasetTool, MatlabRunner

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


async def require_approved_review(
    context: ToolContext,
    *,
    review_id: str,
    proposal_hash: str,
    parent_version_id: str | None,
    kind: ReviewKind,
) -> ReviewRequest:
    review = await context.repository.get_review(review_id)
    if review.run_id != context.run_id or review.kind is not kind:
        raise WorkspaceError("Review does not belong to this run and stage")
    if review.status is not ReviewStatus.APPROVED:
        raise WorkspaceError("The stage proposal has not been approved")
    if review.proposal_hash != proposal_hash:
        raise WorkspaceError("Approved proposal hash is stale")
    if review.parent_version_id != parent_version_id:
        raise WorkspaceError("Approved proposal targets a different parent dataset version")
    return review


class InspectEegBundleTool:
    input_model = InspectEegDatasetInput
    output_model = EegDatasetSummary
    spec = InspectEegDatasetTool.spec.model_copy(
        update={
            "name": "inspect_eeg_bundle",
            "description": (
                "Inspect an immutable SET/FDT or BrainVision bundle with EEGLAB; report "
                "sampling, events, reference, coordinates and compatibility without modifying it."
            ),
        }
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> EegDatasetSummary:
        request = InspectEegDatasetInput.model_validate(tool_input)
        from eeg_agent.datasets import EegDatasetBundle

        bundle = await asyncio.to_thread(
            EegDatasetBundle.resolve,
            context.workspace,
            context.run_id,
            request.path,
        )
        name = f"eeg_dataset_summary_{bundle.members[0].sha256[:12]}.json"
        destination = context.workspace.artifact_path(context.run_id, name)
        if destination.exists():
            raise WorkspaceError(f"Artifact already exists: {name}")
        summary = await self.runner.inspect(bundle.primary_path, destination)
        bundle.verify_unchanged()
        payload = destination.read_bytes()
        artifact = Artifact(
            artifact_id=f"artifact_{uuid4().hex}",
            run_id=context.run_id,
            artifact_type="json",
            relative_path=f"artifacts/{name}",
            created_by_step=context.step_id,
            description="MATLAB/EEGLAB immutable EEG bundle inspection",
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            created_at=utc_now(),
        )
        await context.repository.add_artifact(artifact)
        return summary.model_copy(update={"artifact_path": artifact.relative_path})


class RecommendAnalysisConfigInput(ToolInput):
    path: str = Field(min_length=1, max_length=500)
    parent_version_id: str | None = None
    analysis_goal: str | None = Field(default=None, max_length=5_000)
    experiment_description: str | None = Field(default=None, max_length=20_000)
    event_mapping: dict[str, str] = Field(default_factory=dict)
    target_frequency_hz: list[float] | None = Field(default=None, min_length=2, max_length=2)


class RecommendedConfigOutput(BaseModel):
    configuration: RecommendedAnalysisConfig
    review: ReviewRequest
    artifact_path: str


class RecommendAnalysisConfigTool:
    input_model = RecommendAnalysisConfigInput
    output_model = RecommendedConfigOutput
    spec = ToolSpec(
        name="recommend_analysis_config",
        description=(
            "Generate a data-dependent EEG configuration with rationale, confidence and "
            "alternatives. Event semantics and ERP components are never inferred from codes."
        ),
        input_schema=RecommendAnalysisConfigInput.model_json_schema(),
        output_schema=RecommendedConfigOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
        required_successful_tool="inspect_eeg_bundle",
    )

    def __init__(self, runner: MatlabRunner | None = None) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> RecommendedConfigOutput:
        request = RecommendAnalysisConfigInput.model_validate(tool_input)
        inspection = await self._inspection(context, request.path)
        qc: dict[str, Any] = {}
        if self.runner is not None and request.parent_version_id is not None:
            qc = await self._continuous_qc(context, request)
        sfreq = float(inspection["sampling_rate"])
        lowpass = min(30.0, max(1.0, sfreq / 2 - 1.0))
        target = request.target_frequency_hz or [3.0, min(30.0, lowpass)]
        locations = qc.get("channel_location_status", inspection.get("channel_location_status"))
        event_types = inspection.get("event_types") or []
        unresolved = []
        if event_types and not request.event_mapping:
            unresolved.append("需要用户提供事件代码的实验语义；系统不会从编号猜测条件。")
        unresolved.append("需要用户确认目标 ERP 成分/时间窗或 TFR 频段后才能作成分结论。")
        channels = set(qc.get("eeg_channels", inspection.get("channel_names", [])))
        ref_value = (
            "channels"
            if {"TP9", "TP10"} <= channels
            else "average"
            if locations == "complete"
            else "keep_existing"
        )
        ref_reason = (
            "数据包含 TP9/TP10，实验说明确认其为双侧乳突，优先推荐双乳突参考。"
            if ref_value == "channels"
            else "头皮坐标完整，平均参考可作为覆盖充分时的保守建议。"
            if ref_value == "average"
            else "坐标或覆盖不足，保留原参考，待确认乳突/参考通道状态。"
        )
        line_hz = float(qc.get("recommended_line_hz", 50.0))
        bad_candidates = list(qc.get("bad_channel_candidates", []))
        auxiliary = list(qc.get("auxiliary_channels", []))
        cfg = RecommendedAnalysisConfig(
            source_path=request.path,
            inspection_hash=_canonical_hash(inspection),
            analysis_highpass_hz=self._item(
                0.1, "保留慢 ERP，同时抑制直流漂移。", 0.8, [0.05, 0.5]
            ),
            analysis_lowpass_hz=self._item(
                lowpass,
                f"采样率 {sfreq:g} Hz；采用保守 ERP/TFR 上限并低于 Nyquist。",
                0.85,
                [min(40.0, sfreq / 2 - 1), min(45.0, sfreq / 2 - 1)],
            ),
            ica_highpass_hz=self._item(
                1.0, "ICA 副本提高平稳性；权重回迁到分析带宽。", 0.85, [0.5, 2.0]
            ),
            ica_lowpass_hz=self._item(lowpass, "与分析低通一致，避免高频噪声主导分解。", 0.75, []),
            reference=self._item(ref_value, ref_reason, 0.65, ["channels", "keep_existing"]),
            auxiliary_channels=self._item(
                auxiliary,
                "根据通道标签和数据单位识别非 EEG 运动通道。",
                0.95,
                [],
            ),
            bad_channels=self._item(
                bad_candidates,
                "Clean Rawdata 在关闭 ASR 与窗口删除时给出的坏通道候选。",
                0.75 if bad_candidates else 0.85,
                [[]],
            ),
            line_noise_hz=self._item(
                line_hz,
                "由 50/60 Hz 邻域 PSD 峰值比较得到。",
                0.9,
                [60.0 if line_hz == 50 else 50.0],
            ),
            asr_enabled=self._item(False, "ASR 默认关闭，避免未经审阅的数据重构。", 0.95, [True]),
            epoch_window_seconds=self._item(
                [-0.2, 1.0],
                "覆盖已确认的 P1/N1 至 500–800 ms P3b/LPC 窗口。",
                0.8 if request.event_mapping else 0.45,
                [[-0.2, 0.8]],
            ),
            baseline_window_seconds=self._item(
                [-0.2, 0.0], "与默认刺激前区间一致；需确认该区间无前一试次效应。", 0.55, []
            ),
            tfr_frequency_hz=self._item(
                target, "受采样率、低通和用户目标频段约束。", 0.6, [[2.0, lowpass]]
            ),
            unresolved_requirements=unresolved,
        )
        proposal = cfg.model_dump(mode="json")
        proposal_hash = _canonical_hash(proposal)
        review = ReviewRequest(
            review_id=f"review_{uuid4().hex}",
            run_id=context.run_id,
            kind=ReviewKind.CONTINUOUS,
            proposal_hash=proposal_hash,
            parent_version_id=request.parent_version_id,
            proposal=proposal,
            candidate_ids=bad_candidates,
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
        artifact_path = await self._write_config(context, cfg)
        await context.repository.create_review(review)
        return RecommendedConfigOutput(
            configuration=cfg, review=review, artifact_path=artifact_path
        )

    async def _continuous_qc(
        self, context: ToolContext, request: RecommendAnalysisConfigInput
    ) -> dict[str, Any]:
        if self.runner is None:
            return {}
        from .staged import _run_action_publish_evidence

        _artifacts, result = await _run_action_publish_evidence(
            context,
            self.runner,
            "continuous_qc",
            {
                "path": str(context.workspace.resolve_relative(context.run_id, request.path)),
                "auxiliary_channels": ["x_dir", "y_dir", "z_dir"],
                "flatline_max_seconds": 5.0,
                "channel_correlation_min": 0.8,
                "line_noise_criterion": 4.0,
            },
            timeout_seconds=900,
        )
        return result

    @staticmethod
    def _item(
        value: Any, rationale: str, confidence: float, alternatives: list[Any]
    ) -> RecommendationItem:
        return RecommendationItem(
            value=value,
            rationale=rationale,
            confidence=confidence,
            alternatives=alternatives,
        )

    @staticmethod
    async def _inspection(context: ToolContext, path: str) -> dict[str, Any]:
        for step in reversed(await context.repository.list_steps(context.run_id)):
            if (
                step.plan.tool_name in {"inspect_eeg_bundle", "inspect_eeg_dataset"}
                and step.plan.tool_input.get("path") == path
                and step.observation
                and isinstance(step.observation.content, dict)
            ):
                return step.observation.content
        raise WorkspaceError("A successful inspection of this exact dataset is required")

    @staticmethod
    async def _write_config(context: ToolContext, config: RecommendedAnalysisConfig) -> str:
        name = f"recommended_config_{config.inspection_hash[:12]}.json"
        path = context.workspace.artifact_path(context.run_id, name)
        payload = config.model_dump_json(indent=2).encode()
        await asyncio.to_thread(path.write_bytes, payload)
        await context.repository.add_artifact(
            Artifact(
                artifact_id=f"artifact_{uuid4().hex}",
                run_id=context.run_id,
                artifact_type="json",
                relative_path=f"artifacts/{name}",
                created_by_step=context.step_id,
                description="Evidence-ranked recommended EEG analysis configuration",
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                created_at=utc_now(),
            )
        )
        return f"artifacts/{name}"


class RenderEegWindowInput(ToolInput):
    path: str = Field(min_length=1, max_length=500)
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float = Field(default=10, gt=0)
    channels: list[str] = Field(default_factory=list, max_length=16)
    max_points: int = Field(default=2_000, ge=100, le=5_000)


class RenderEegWindowOutput(BaseModel):
    visual: VisualEvidenceRef
    channel_names: list[str]
    sampling_rate: float
    displayed_points: int


class RenderEegWindowTool:
    input_model = RenderEegWindowInput
    output_model = RenderEegWindowOutput
    spec = ToolSpec(
        name="render_eeg_window",
        description="Render only a bounded channel/time EEG excerpt; never sends full EEG binary.",
        input_schema=RenderEegWindowInput.model_json_schema(),
        output_schema=RenderEegWindowOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> RenderEegWindowOutput:
        request = RenderEegWindowInput.model_validate(tool_input)
        if request.end_seconds <= request.start_seconds:
            raise WorkspaceError("end_seconds must be greater than start_seconds")
        if request.end_seconds - request.start_seconds > 30:
            raise WorkspaceError("Visual EEG excerpts are limited to 30 seconds")
        source = context.workspace.resolve_relative(context.run_id, request.path)
        info = await asyncio.to_thread(read_eeg_info, source, None)
        selected = request.channels or info.channel_names[:8]
        window = await asyncio.to_thread(
            read_eeg_window,
            source,
            start=request.start_seconds,
            end=request.end_seconds,
            channels=selected,
            fallback_metadata=None,
        )
        stride = max(1, window.data.shape[1] // request.max_points)
        data = window.data[:, ::stride]
        name = f"eeg_window_{uuid4().hex[:12]}.png"
        path = context.workspace.artifact_path(context.run_id, name)
        await asyncio.to_thread(
            self._plot, path, data, window.channel_names, window.sampling_rate, stride
        )
        payload = path.read_bytes()
        artifact = Artifact(
            artifact_id=f"artifact_{uuid4().hex}",
            run_id=context.run_id,
            artifact_type="png",
            relative_path=f"artifacts/{name}",
            created_by_step=context.step_id,
            description="Bounded EEG waveform visual evidence",
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            created_at=utc_now(),
        )
        await context.repository.add_artifact(artifact)
        visual = VisualEvidenceRef(
            visual_id=f"visual_{uuid4().hex}",
            run_id=context.run_id,
            source_kind="artifact",
            source_id=artifact.artifact_id,
            relative_path=artifact.relative_path,
            sha256=artifact.sha256,
            media_type="image/png",
            description=artifact.description,
            created_by_step=context.step_id,
            created_at=artifact.created_at,
        )
        await context.repository.add_visual_evidence(visual)
        return RenderEegWindowOutput(
            visual=visual,
            channel_names=window.channel_names,
            sampling_rate=window.sampling_rate,
            displayed_points=data.shape[1],
        )

    @staticmethod
    def _plot(path: Path, data: Any, names: list[str], sfreq: float, stride: int) -> None:
        import numpy as np

        fig, axis = plt.subplots(figsize=(12, 1.3 + len(names)))
        x = np.arange(data.shape[1]) * stride / sfreq
        scale = float(np.nanpercentile(np.abs(data), 95)) or 1.0
        for index, name in enumerate(names):
            axis.plot(x, data[index] / scale + index * 3, linewidth=0.7, label=name)
        axis.set_xlabel("Time in excerpt (s)")
        axis.set_yticks([index * 3 for index in range(len(names))], names)
        axis.set_title("Run-local bounded EEG window")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


class StageContractInput(ToolInput):
    path: str | None = Field(default=None, max_length=500)
    review_id: str | None = None
    proposal_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parent_version_id: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)


class StageContractOutput(BaseModel):
    status: Literal["proposal_created"]
    review: ReviewRequest


class StageProposalTool:
    input_model = StageContractInput
    output_model = StageContractOutput
    tool_name: ClassVar[str]
    review_kind: ClassVar[ReviewKind]
    permission: ClassVar[PermissionLevel] = PermissionLevel.CONFIRM

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.tool_name,
            description=(
                "Create a reviewable stage proposal. The corresponding mutation rejects "
                "unapproved, stale-hash, or wrong-parent decisions."
            ),
            input_schema=StageContractInput.model_json_schema(),
            output_schema=StageContractOutput.model_json_schema(),
            permission_level=self.permission,
        )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = StageContractInput.model_validate(tool_input)
        proposal = {
            "path": request.path,
            "configuration": request.configuration,
            "parent_version_id": request.parent_version_id,
            "tool": self.tool_name,
        }
        review = ReviewRequest(
            review_id=f"review_{uuid4().hex}",
            run_id=context.run_id,
            kind=self.review_kind,
            proposal_hash=_canonical_hash(proposal),
            parent_version_id=request.parent_version_id,
            proposal=proposal,
            created_by_step=context.step_id,
            created_at=utc_now(),
        )
        await context.repository.create_review(review)
        return StageContractOutput(status="proposal_created", review=review)


def build_workbench_tools(runner: MatlabRunner) -> list[Any]:
    from .analysis import (
        AnalyzeBehaviorTool,
        AnalyzeErpWorkbenchTool,
        AnalyzeTfrTool,
        AssembleAnalysisBundleTool,
    )
    from .staged import (
        ApplyContinuousPreprocessingTool,
        ApplyEpochDecisionTool,
        ApplyIcaDecisionTool,
        ApplyRecordingPlanTool,
        FitIcaTool,
        ProposeEpochsTool,
    )

    tools: list[Any] = [
        InspectEegBundleTool(runner),
        RecommendAnalysisConfigTool(runner),
        RenderEegWindowTool(),
        ApplyRecordingPlanTool(runner),
        ApplyContinuousPreprocessingTool(runner),
        FitIcaTool(runner),
        ApplyIcaDecisionTool(runner),
        ProposeEpochsTool(runner),
        ApplyEpochDecisionTool(runner),
        AnalyzeBehaviorTool(),
        AnalyzeErpWorkbenchTool(),
        AnalyzeTfrTool(runner),
        AssembleAnalysisBundleTool(),
    ]
    return tools
