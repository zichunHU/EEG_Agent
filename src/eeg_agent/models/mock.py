"""Deterministic offline model used for tests and local demonstrations."""

# ruff: noqa: E501

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from eeg_agent.domain import (
    Observation,
    ObservationStatus,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    UserInputStatus,
    VerificationDecision,
    VerificationStatus,
)

from .base import ModelContext, RagQueryRequest, RagRetrievalDecision


class MockModelClient:
    """A deterministic planner that demonstrates the full pause/resume lifecycle."""

    def __init__(self, scripted_plans: Iterable[PlannerDecision] | None = None) -> None:
        self._scripted_plans = list(scripted_plans or [])

    async def plan(self, context: ModelContext) -> PlannerDecision:
        if self._scripted_plans:
            return self._scripted_plans.pop(0)

        raw_eeg = _first_file(context, (".set", ".vhdr"))
        if raw_eeg is not None:
            if _preprocessing_requested(context.run.goal.goal):
                return self._plan_preprocessing_run(context, raw_eeg)
            return self._plan_inspection_run(context, raw_eeg)

        result_table = _first_file(context, (".csv", ".tsv", ".xlsx", ".json"))
        if result_table is not None:
            return self._plan_result_table_run(context, result_table)

        return self._plan_generic_run(context)

    def _plan_inspection_run(self, context: ModelContext, raw_eeg: Any) -> PlannerDecision:
        active = _active_skills(context)
        catalog = _skill_catalog(context)

        if "eeglab-dataset-inspection" in catalog and "eeglab-dataset-inspection" not in active:
            return PlannerDecision(
                reasoning_summary="Activating eeglab-dataset-inspection before the audited dataset check.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="eeglab-dataset-inspection",
                risk_level=RiskLevel.LOW,
            )
        if not _successful_tool(context, "inspect_eeg_bundle"):
            return PlannerDecision(
                reasoning_summary=f"Calling inspect_eeg_bundle on {raw_eeg.original_name} to obtain dataset metadata.",
                action=PlanAction.TOOL,
                tool_name="inspect_eeg_bundle",
                tool_input={"path": raw_eeg.relative_path},
                expected_observation="A structured EEG dataset summary is generated.",
                risk_level=RiskLevel.MEDIUM,
            )
        if "markdown-report-authoring" in catalog and "markdown-report-authoring" not in active:
            return PlannerDecision(
                reasoning_summary="Activating markdown-report-authoring to generate the required inspection report.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="markdown-report-authoring",
                risk_level=RiskLevel.LOW,
            )
        if not _has_markdown_report(context):
            summary = _inspection_summary(context)
            dataset_name = _safe_report_stem(
                str(summary.get("dataset_name") or Path(raw_eeg.original_name).stem)
            )
            return PlannerDecision(
                reasoning_summary="Generating a Markdown inspection report grounded in eeg_dataset_summary.json.",
                action=PlanAction.TOOL,
                tool_name="write_markdown_report",
                tool_input={
                    "name": f"{dataset_name}_inspection_report.md",
                    "content": _render_inspection_report(summary, raw_eeg.original_name),
                    "description": f"{dataset_name} 的 EEG 数据集只读检查报告",
                },
                expected_observation="已生成可下载的中文 Markdown 检查报告。",
                risk_level=RiskLevel.MEDIUM,
            )
        return PlannerDecision(
            reasoning_summary="Dataset inspection summary and Markdown report have both been generated.",
            action=PlanAction.FINISH,
            final_response=(
                "EEG 数据集只读检查已完成，已生成结构化 summary JSON 和 Markdown 检查报告。"
            ),
            risk_level=RiskLevel.LOW,
        )

    def _plan_preprocessing_run(self, context: ModelContext, raw_eeg: Any) -> PlannerDecision:
        active = _active_skills(context)
        catalog = _skill_catalog(context)

        if "eeglab-dataset-inspection" in catalog and "eeglab-dataset-inspection" not in active:
            return PlannerDecision(
                reasoning_summary="Inspecting the uploaded EEG dataset before controlled preprocessing.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="eeglab-dataset-inspection",
                risk_level=RiskLevel.LOW,
            )
        if not _successful_tool(context, "inspect_eeg_bundle"):
            return PlannerDecision(
                reasoning_summary="Running the audited read-only EEG dataset inspection first.",
                action=PlanAction.TOOL,
                tool_name="inspect_eeg_bundle",
                tool_input={"path": raw_eeg.relative_path},
                risk_level=RiskLevel.MEDIUM,
            )
        if (
            "eeglab-continuous-preprocessing" in catalog
            and "eeglab-continuous-preprocessing" not in active
        ):
            return PlannerDecision(
                reasoning_summary="Activating the controlled continuous EEG preprocessing skill.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="eeglab-continuous-preprocessing",
                risk_level=RiskLevel.LOW,
            )
        recording_reviews = [
            review for review in context.reviews if review.kind.value == "recording"
        ]
        recording_versions = [
            version for version in context.dataset_versions if version.stage.value == "recording"
        ]
        if not recording_reviews:
            return PlannerDecision(
                reasoning_summary="Creating an event-integrity recording proposal before mutation.",
                action=PlanAction.TOOL,
                tool_name="apply_recording_plan",
                tool_input={"paths": [raw_eeg.relative_path]},
                risk_level=RiskLevel.MEDIUM,
            )
        recording_review = recording_reviews[-1]
        if recording_review.status.value == "approved" and not recording_versions:
            return PlannerDecision(
                reasoning_summary="Applying the approved immutable recording proposal.",
                action=PlanAction.TOOL,
                tool_name="apply_recording_plan",
                tool_input={
                    "paths": list(recording_review.proposal["paths"]),
                    "review_id": recording_review.review_id,
                    "proposal_hash": recording_review.proposal_hash,
                },
                risk_level=RiskLevel.MEDIUM,
            )
        if recording_versions:
            recording = recording_versions[-1]
            source = next(
                item.relative_path
                for item in recording.artifacts
                if item.relative_path.endswith(".set")
            )
            if not _successful_tool_for_path(context, "inspect_eeg_bundle", source):
                return PlannerDecision(
                    reasoning_summary=(
                        "Inspecting the exact newly derived recording dataset before configuration."
                    ),
                    action=PlanAction.TOOL,
                    tool_name="inspect_eeg_bundle",
                    tool_input={"path": source},
                    risk_level=RiskLevel.MEDIUM,
                )
            continuous_reviews = [
                review for review in context.reviews if review.kind.value == "continuous"
            ]
            if not continuous_reviews:
                return PlannerDecision(
                    reasoning_summary="Generating a data-dependent continuous EEG configuration.",
                    action=PlanAction.TOOL,
                    tool_name="recommend_analysis_config",
                    tool_input={
                        "path": source,
                        "parent_version_id": recording.version_id,
                        "event_mapping": (
                            context.paradigm.events if context.paradigm is not None else {}
                        ),
                    },
                    risk_level=RiskLevel.LOW,
                )
            continuous_review = continuous_reviews[-1]
            continuous_versions = [
                version
                for version in context.dataset_versions
                if version.stage.value == "continuous"
            ]
            if continuous_review.status.value == "approved" and not continuous_versions:
                proposal = {
                    **continuous_review.proposal,
                    **continuous_review.config_overrides,
                }

                def recommended(name: str, fallback: Any) -> Any:
                    value = proposal.get(name, fallback)
                    return value.get("value", fallback) if isinstance(value, dict) else value

                return PlannerDecision(
                    reasoning_summary="Applying exactly the approved continuous configuration.",
                    action=PlanAction.TOOL,
                    tool_name="apply_continuous_preprocessing",
                    tool_input={
                        "path": source,
                        "parent_version_id": recording.version_id,
                        "review_id": continuous_review.review_id,
                        "proposal_hash": continuous_review.proposal_hash,
                        "analysis_highpass_hz": recommended("analysis_highpass_hz", 0.1),
                        "analysis_lowpass_hz": recommended("analysis_lowpass_hz", 30.0),
                        "ica_highpass_hz": recommended("ica_highpass_hz", 1.0),
                        "ica_lowpass_hz": recommended("ica_lowpass_hz", 30.0),
                        "reference_mode": recommended("reference", "channels"),
                        "reference_channels": ["TP9", "TP10"],
                        "auxiliary_channels": recommended(
                            "auxiliary_channels", ["x_dir", "y_dir", "z_dir"]
                        ),
                        "bad_channels": list(continuous_review.selected_candidate_ids),
                        "asr_enabled": recommended("asr_enabled", False),
                    },
                    risk_level=RiskLevel.MEDIUM,
                )
        if "markdown-report-authoring" in catalog and "markdown-report-authoring" not in active:
            return PlannerDecision(
                reasoning_summary="Activating markdown-report-authoring for preprocessing provenance.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="markdown-report-authoring",
                risk_level=RiskLevel.LOW,
            )
        if not _has_markdown_report(context):
            return PlannerDecision(
                reasoning_summary="Writing a Markdown summary of the controlled preprocessing artifacts.",
                action=PlanAction.TOOL,
                tool_name="write_markdown_report",
                tool_input={
                    "name": "summary.md",
                    "content": _render_preprocessing_report(context),
                    "description": "Controlled continuous EEG preprocessing summary",
                },
                risk_level=RiskLevel.MEDIUM,
            )
        return PlannerDecision(
            reasoning_summary="Controlled preprocessing artifacts and Markdown summary are complete.",
            action=PlanAction.FINISH,
            final_response="连续 EEG 预处理已完成；请下载并审阅派生数据集与 QC artifacts。",
            risk_level=RiskLevel.LOW,
        )

    def _plan_result_table_run(self, context: ModelContext, result_table: Any) -> PlannerDecision:
        active = _active_skills(context)
        catalog = _skill_catalog(context)
        tool_names = _tool_names(context)

        if "input-triage" in catalog and "input-triage" not in active:
            return PlannerDecision(
                reasoning_summary="Activating input-triage before parsing the uploaded table.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="input-triage",
                risk_level=RiskLevel.LOW,
            )
        if not _successful_tool(context, "parse_result_table"):
            return PlannerDecision(
                reasoning_summary="Parsing the uploaded statistical result table into structured evidence.",
                action=PlanAction.TOOL,
                tool_name="parse_result_table",
                tool_input={"path": result_table.relative_path},
                risk_level=RiskLevel.LOW,
            )
        if "write_artifact" not in tool_names:
            return PlannerDecision(
                reasoning_summary="Writing an auditable note after parsing the result table.",
                action=PlanAction.TOOL,
                tool_name="write_artifact",
                tool_input={
                    "name": "analysis_notes.md",
                    "content": (
                        "# 统计表解析说明\n\n"
                        "`parse_result_table` 已生成 `artifacts/parsed_results.json`。\n"
                    ),
                    "description": "Result-table parsing note",
                },
                risk_level=RiskLevel.MEDIUM,
            )
        answered = [
            request
            for request in context.user_requests
            if request.status is UserInputStatus.ANSWERED
        ]
        if not answered:
            return PlannerDecision(
                reasoning_summary="Requesting the user's preferred interpretation focus before the final report.",
                action=PlanAction.ASK_USER,
                question="请补充本次统计结果摘要希望强调的分析重点。",
                risk_level=RiskLevel.LOW,
            )
        if "evidence-bounded-interpretation" in catalog and (
            "evidence-bounded-interpretation" not in active
        ):
            return PlannerDecision(
                reasoning_summary="Activating evidence-bounded interpretation before report writing.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="evidence-bounded-interpretation",
                risk_level=RiskLevel.LOW,
            )
        if "markdown-report-authoring" in catalog and "markdown-report-authoring" not in active:
            return PlannerDecision(
                reasoning_summary="Activating markdown-report-authoring for the final report.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="markdown-report-authoring",
                risk_level=RiskLevel.LOW,
            )
        if not _has_markdown_report(context):
            return PlannerDecision(
                reasoning_summary="Writing a concise report grounded in parsed result-table evidence.",
                action=PlanAction.TOOL,
                tool_name="write_markdown_report",
                tool_input={
                    "name": "summary.md",
                    "content": "# 统计结果摘要\n\n结构化统计事实已保存到 `artifacts/parsed_results.json`。\n",
                    "description": "Parsed statistical evidence summary",
                },
                risk_level=RiskLevel.MEDIUM,
            )
        return PlannerDecision(
            reasoning_summary="Parsed evidence and Markdown report are complete.",
            action=PlanAction.FINISH,
            final_response="统计结果解析与 Markdown 报告已完成。",
            risk_level=RiskLevel.LOW,
        )

    def _plan_generic_run(self, context: ModelContext) -> PlannerDecision:
        active = _active_skills(context)
        catalog = _skill_catalog(context)
        tool_names = _tool_names(context)

        if "list_workspace" not in tool_names:
            return PlannerDecision(
                reasoning_summary="Listing uploaded files and existing artifacts before planning outputs.",
                action=PlanAction.TOOL,
                tool_name="list_workspace",
                tool_input={},
                risk_level=RiskLevel.LOW,
            )
        if "write_artifact" not in tool_names:
            return PlannerDecision(
                reasoning_summary="Writing an initial auditable note for the generic harness path.",
                action=PlanAction.TOOL,
                tool_name="write_artifact",
                tool_input={
                    "name": "analysis_notes.md",
                    "content": f"# 初始分析说明\n\nRun 目标：{context.run.goal.goal}\n",
                    "description": "Generic initial analysis note",
                },
                risk_level=RiskLevel.MEDIUM,
            )
        answered = [
            request
            for request in context.user_requests
            if request.status is UserInputStatus.ANSWERED
        ]
        if not answered:
            return PlannerDecision(
                reasoning_summary="Requesting the user's preferred focus before writing the final report.",
                action=PlanAction.ASK_USER,
                question="请补充本次演示最希望强调的分析重点。",
                risk_level=RiskLevel.LOW,
            )
        if "markdown-report-authoring" in catalog and "markdown-report-authoring" not in active:
            return PlannerDecision(
                reasoning_summary="Activating markdown-report-authoring for a grounded harness report.",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="markdown-report-authoring",
                risk_level=RiskLevel.LOW,
            )
        if not _has_markdown_report(context):
            return PlannerDecision(
                reasoning_summary="Writing a minimal Markdown report for the provided materials.",
                action=PlanAction.TOOL,
                tool_name="write_markdown_report",
                tool_input={
                    "name": "summary.md",
                    "content": (
                        "# Harness 摘要\n\n"
                        f"Run 目标：{context.run.goal.goal}\n\n"
                        f"用户强调重点：{answered[-1].answer}\n\n"
                        "当前没有可执行的 EEG 检查或统计表解析输入。\n"
                    ),
                    "description": "Generic harness summary",
                },
                risk_level=RiskLevel.MEDIUM,
            )
        return PlannerDecision(
            reasoning_summary="Generic Markdown report is complete.",
            action=PlanAction.FINISH,
            final_response="Harness 演示已完成，产物 summary.md 已生成。",
            risk_level=RiskLevel.LOW,
        )

    async def plan_rag_retrieval(
        self,
        context: ModelContext,
        *,
        max_queries_remaining: int,
        retrieval_required: bool,
        excluded_queries: list[str] | None = None,
    ) -> RagRetrievalDecision:
        excluded = {
            " ".join(str(query).split()).casefold()
            for query in (excluded_queries or [])
            if str(query).strip()
        }
        if max_queries_remaining <= 0:
            return RagRetrievalDecision(
                reasoning_summary="The report-boundary RAG query budget is exhausted.",
                should_retrieve=False,
                request=None,
            )

        latest_analysis_index = max(
            (
                index
                for index, step in enumerate(context.steps)
                if step.plan.tool_name in {"analyze_behavior", "analyze_erp", "analyze_tfr"}
                and step.observation is not None
                and step.observation is not None
            ),
            default=-1,
        )
        if latest_analysis_index < 0:
            return RagRetrievalDecision(
                reasoning_summary="No ended scientific-analysis phase requires a literature lookup.",
                should_retrieve=False,
                request=None,
            )
        if any(
            step.plan.tool_name == "rag_retrieve"
            for step in context.steps[latest_analysis_index + 1 :]
        ):
            return RagRetrievalDecision(
                reasoning_summary="The mock planner treats the existing post-analysis retrieval as sufficient.",
                should_retrieve=False,
                request=None,
            )

        for step in reversed(context.steps[: latest_analysis_index + 1]):
            if (
                step.plan.tool_name != "analyze_erp"
                or step.observation is None
                or step.observation.status is not ObservationStatus.SUCCESS
                or not isinstance(step.observation.content, dict)
            ):
                continue
            result = step.observation.content.get("result", step.observation.content)
            components = result.get("components", []) if isinstance(result, dict) else []
            row = next((item for item in components if isinstance(item, dict)), None)
            if row is not None:
                component = str(row.get("component") or "ERP")
                condition = str(row.get("condition") or "experimental condition")
                reference = str(
                    row.get("reference")
                    or result.get("reference_condition")
                    or "reference condition"
                )
                query = (
                    f"{component} EEG ERP {condition} versus {reference} direct empirical "
                    "evidence cognitive interpretation limitations"
                )
                if " ".join(query.split()).casefold() not in excluded:
                    return RagRetrievalDecision(
                        reasoning_summary="Search the first observed ERP contrast for direct empirical interpretation evidence.",
                        should_retrieve=True,
                        request=RagQueryRequest(
                            query=query,
                            purpose="Ground the observed ERP contrast in traceable empirical literature.",
                            retrieval_strategy="fast",
                            top_k=6,
                            focus_conditions=[value for value in (condition, reference) if value],
                            focus_components=[component],
                        ),
                    )

        query = f"{context.run.goal.goal} EEG empirical literature interpretation limitations"
        if " ".join(query.split()).casefold() in excluded:
            return RagRetrievalDecision(
                reasoning_summary="The remaining mock query would duplicate an earlier retrieval.",
                should_retrieve=False,
                request=None,
            )
        return RagRetrievalDecision(
            reasoning_summary="Search literature relevant to the completed EEG analysis goal.",
            should_retrieve=True,
            request=RagQueryRequest(
                query=query,
                purpose="Provide literature context for the completed analysis.",
                retrieval_strategy="fast",
                top_k=6,
            ),
        )

    async def verify(
        self,
        context: ModelContext,
        decision: PlannerDecision,
        observation: Observation | None,
    ) -> VerificationDecision:
        del context
        if decision.action is PlanAction.FINISH:
            return VerificationDecision(
                status=VerificationStatus.COMPLETE,
                reasoning_summary="Planner submitted a final response after required artifacts were produced.",
                final_response=decision.final_response,
            )
        if observation and observation.status is ObservationStatus.ERROR:
            return VerificationDecision(
                status=VerificationStatus.CONTINUE,
                reasoning_summary="Tool failed; planner can revise based on the structured error.",
                missing_requirements=[observation.message or "Tool execution failed"],
            )
        return VerificationDecision(
            status=VerificationStatus.CONTINUE,
            reasoning_summary="Current step advanced the run, but completion requirements are not yet satisfied.",
        )

    async def close(self) -> None:
        return None


def _active_skills(context: ModelContext) -> set[str]:
    return {skill.name for skill in context.active_skills}


def _skill_catalog(context: ModelContext) -> set[str]:
    return {skill.name for skill in context.skill_catalog}


def _tool_names(context: ModelContext) -> list[str | None]:
    return [step.plan.tool_name for step in context.steps]


def _first_file(context: ModelContext, suffixes: tuple[str, ...]) -> Any | None:
    return next(
        (file for file in context.files if file.original_name.lower().endswith(suffixes)),
        None,
    )


def _preprocessing_requested(goal: str) -> bool:
    lowered = goal.lower()
    return any(
        trigger in lowered
        for trigger in ("预处理", "preprocess", "resting-state", "continuous eeg", "qc")
    )


def _successful_tool(context: ModelContext, tool_name: str) -> bool:
    return any(
        step.plan.tool_name == tool_name
        and step.observation is not None
        and step.observation.status is ObservationStatus.SUCCESS
        for step in context.steps
    )


def _successful_tool_for_path(context: ModelContext, tool_name: str, path: str) -> bool:
    return any(
        step.plan.tool_name == tool_name
        and step.plan.tool_input.get("path") == path
        and step.observation is not None
        and step.observation.status is ObservationStatus.SUCCESS
        for step in context.steps
    )


def _has_markdown_report(context: ModelContext) -> bool:
    return any(
        step.plan.tool_name == "write_markdown_report"
        and isinstance(step.plan.tool_input.get("name"), str)
        and step.observation is not None
        and step.observation.status is ObservationStatus.SUCCESS
        for step in context.steps
    )


def _inspection_summary(context: ModelContext) -> dict[str, Any]:
    for step in context.steps:
        if (
            step.plan.tool_name == "inspect_eeg_bundle"
            and step.observation is not None
            and isinstance(step.observation.content, dict)
        ):
            return step.observation.content
    return {}


def _safe_report_stem(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip())
    return cleaned or "eeg_dataset"


def _list_value(mapping: dict[str, Any], key: str) -> list[Any]:
    value = mapping.get(key)
    return value if isinstance(value, list) else []


def _render_inspection_report(summary: dict[str, Any], source_name: str) -> str:
    dataset = summary.get("dataset_name") or Path(source_name).stem
    channel_names = _list_value(summary, "channel_names")
    event_types = _list_value(summary, "event_types")
    bad_channels = _list_value(summary, "declared_bad_channels")
    warnings = _list_value(summary, "warnings")
    return "\n".join(
        [
            f"# EEG 数据集检查报告：{dataset}",
            "",
            "## 检查背景",
            f"- 源文件：`{source_name}`",
            "- 方法：通过 `inspect_eeg_bundle` 调用 MATLAB/EEGLAB 进行只读检查。",
            "- 本次检查未执行滤波、重参考、ICA、分段或伪迹剔除。",
            "",
            "## 1. 数据集格式",
            f"- 格式：{summary.get('file_format', '未知')}",
            "",
            "## 2. 采样率与通道数量",
            f"- 采样率：{summary.get('sampling_rate', '未知')} Hz",
            f"- 通道数：{summary.get('channel_count', len(channel_names))}",
            "",
            "## 3. 数据点、试次与时长",
            f"- 总数据点数：{summary.get('point_count', '未知')}",
            f"- 试次数：{summary.get('trial_count', '未知')}",
            f"- 总时长：{summary.get('duration_seconds', '未知')} 秒",
            f"- 时间范围：{summary.get('time_min_seconds', '未知')}–{summary.get('time_max_seconds', '未知')} 秒",
            "",
            "## 4. 事件数量与类型",
            f"- 事件数：{summary.get('event_count', '未知')}",
            "- 事件类型：" + ("、".join(f"`{item}`" for item in event_types) or "未报告"),
            "",
            "## 5. 通道名称、参考方式与坏通道",
            "- 通道名称：" + ("、".join(f"`{item}`" for item in channel_names) or "未报告"),
            f"- 参考方式：{summary.get('reference') or '未知'}",
            "- 已声明坏通道：" + ("、".join(f"`{item}`" for item in bad_channels) or "无"),
            "",
            "## 6. 警告",
            *(f"- {item}" for item in warnings),
            *([] if warnings else ["- 检查工具未返回警告。"]),
            "",
            "## 执行环境",
            f"- EEGLAB 版本：{summary.get('eeglab_version', '未知')}",
            f"- MATLAB 版本：{summary.get('matlab_version', '未知')}",
            "- 结构化产物：`artifacts/eeg_dataset_summary_<sha256>.json`",
            "",
            "## 限制",
            "- 本报告基于受审计检查工具返回的元数据。",
            "- 本次 Run 未对信号进行清理、校正，也未将结果解释为科学效应。",
            "- 事件编码的含义必须结合实验设计说明进行解释。",
            "",
        ]
    )


def _parse_overrides(answer: str) -> dict[str, object]:
    if answer.strip().lower() == "default":
        return {}
    parsed = json.loads(answer)
    if not isinstance(parsed, dict):
        raise ValueError("Preprocessing overrides must be a JSON object")
    return parsed


def _render_preprocessing_report(context: ModelContext) -> str:
    preprocessing_step = next(
        step for step in context.steps if step.plan.tool_name == "apply_continuous_preprocessing"
    )
    content = (
        preprocessing_step.observation.content
        if preprocessing_step.observation
        and isinstance(preprocessing_step.observation.content, dict)
        else {}
    )
    artifacts = _list_value(content, "artifacts")
    paths = [
        item.get("relative_path")
        for item in artifacts
        if isinstance(item, dict) and isinstance(item.get("relative_path"), str)
    ]
    lines = [
        "# 连续 EEG 预处理摘要",
        "",
        "已通过受控 MATLAB 入口生成派生数据与 QC artifact。",
        "",
        "## 产物",
        "",
        *(f"- `{path}`" for path in paths),
        "",
        "## 限制",
        "",
        "- 预处理产物用于质量控制与后续分析准备，不构成科学结论。",
        "",
    ]
    return "\n".join(lines)
