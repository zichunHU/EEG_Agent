"""Deterministic offline model used for tests and local demonstrations."""

from __future__ import annotations

import json
from collections.abc import Iterable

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

from .base import ModelContext


class MockModelClient:
    """A deterministic planner that demonstrates the full pause/resume lifecycle."""

    def __init__(self, scripted_plans: Iterable[PlannerDecision] | None = None) -> None:
        self._scripted_plans = list(scripted_plans or [])

    async def plan(self, context: ModelContext) -> PlannerDecision:
        if self._scripted_plans:
            return self._scripted_plans.pop(0)

        active_skills = {skill.name for skill in context.active_skills}
        catalog = {skill.name for skill in context.skill_catalog}
        if "input-triage" in catalog and "input-triage" not in active_skills:
            return PlannerDecision(
                reasoning_summary="先激活输入分流指南，再检查上传材料。",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="input-triage",
                risk_level=RiskLevel.LOW,
            )

        tool_names = [step.plan.tool_name for step in context.steps]
        if "list_workspace" not in tool_names:
            return PlannerDecision(
                reasoning_summary="先检查运行目录中的可用材料。",
                action=PlanAction.TOOL,
                tool_name="list_workspace",
                tool_input={},
                expected_observation="获得上传文件与已有产物清单。",
                risk_level=RiskLevel.LOW,
            )

        raw_eeg = next(
            (
                file
                for file in context.files
                if file.original_name.lower().endswith((".set", ".vhdr"))
            ),
            None,
        )
        preprocessing_requested = raw_eeg is not None and any(
            trigger in context.run.goal.goal.lower()
            for trigger in ("预处理", "preprocess", "resting-state", "continuous eeg")
        )
        if raw_eeg is not None:
            if (
                "eeglab-dataset-inspection" in catalog
                and "eeglab-dataset-inspection" not in active_skills
            ):
                return PlannerDecision(
                    reasoning_summary="原始 EEG 需要通过受审的 EEGLAB 检查指南处理。",
                    action=PlanAction.ACTIVATE_SKILL,
                    skill_name="eeglab-dataset-inspection",
                    risk_level=RiskLevel.LOW,
                )
            if "inspect_eeg_dataset" not in tool_names:
                return PlannerDecision(
                    reasoning_summary="调用只读 MATLAB/EEGLAB 入口生成数据集元信息。",
                    action=PlanAction.TOOL,
                    tool_name="inspect_eeg_dataset",
                    tool_input={"path": raw_eeg.relative_path},
                    expected_observation="生成结构化 EEG 数据集摘要。",
                    risk_level=RiskLevel.MEDIUM,
                )
            if preprocessing_requested:
                if (
                    "eeglab-continuous-preprocessing" in catalog
                    and "eeglab-continuous-preprocessing" not in active_skills
                ):
                    return PlannerDecision(
                        reasoning_summary="连续 EEG 预处理需要专用受控指南。",
                        action=PlanAction.ACTIVATE_SKILL,
                        skill_name="eeglab-continuous-preprocessing",
                        risk_level=RiskLevel.LOW,
                    )
                if "preprocess_continuous_eeg" not in tool_names:
                    answered = [
                        request
                        for request in context.user_requests
                        if request.status is UserInputStatus.ANSWERED
                    ]
                    if not answered:
                        return PlannerDecision(
                            reasoning_summary="预处理前需要确认默认 profile 或提供结构化覆盖参数。",
                            action=PlanAction.ASK_USER,
                            question=(
                                "回复 default 使用 continuous-qc-v1，或提供 JSON 覆盖参数（例如 "
                                '{"highpass_hz": 0.5, "reference_mode": "keep_existing"}）。'
                            ),
                            expected_observation="获得受控预处理参数。",
                            risk_level=RiskLevel.LOW,
                        )
                    answer = (answered[-1].answer or "").strip()
                    overrides: dict[str, object] = {}
                    if answer.lower() != "default":
                        try:
                            parsed = json.loads(answer)
                        except json.JSONDecodeError:
                            return PlannerDecision(
                                reasoning_summary="Mock 只能接受 default 或 JSON 参数覆盖。",
                                action=PlanAction.ASK_USER,
                                question="请回复 default，或提供一个合法 JSON 对象作为参数覆盖。",
                                risk_level=RiskLevel.LOW,
                            )
                        if not isinstance(parsed, dict):
                            return PlannerDecision(
                                reasoning_summary="参数覆盖必须是 JSON 对象。",
                                action=PlanAction.ASK_USER,
                                question="请回复 default，或提供一个 JSON 对象作为参数覆盖。",
                                risk_level=RiskLevel.LOW,
                            )
                        overrides = parsed
                    return PlannerDecision(
                        reasoning_summary="调用固定 MATLAB 入口生成可追溯的连续 EEG 派生产物。",
                        action=PlanAction.TOOL,
                        tool_name="preprocess_continuous_eeg",
                        tool_input={"path": raw_eeg.relative_path, **overrides},
                        expected_observation="生成不可覆盖的 SET/FDT、QC 和溯源 Artifact。",
                        risk_level=RiskLevel.MEDIUM,
                    )
                preprocessing_step = next(
                    step
                    for step in context.steps
                    if step.plan.tool_name == "preprocess_continuous_eeg"
                )
                preprocessing = (
                    preprocessing_step.observation.content
                    if preprocessing_step.observation
                    and isinstance(preprocessing_step.observation.content, dict)
                    else {}
                )
                if "markdown-report-authoring" in catalog and (
                    "markdown-report-authoring" not in active_skills
                ):
                    return PlannerDecision(
                        reasoning_summary="为受控预处理产物激活 Markdown 报告规范。",
                        action=PlanAction.ACTIVATE_SKILL,
                        skill_name="markdown-report-authoring",
                        risk_level=RiskLevel.LOW,
                    )
                if not any(
                    step.plan.tool_name == "write_markdown_report"
                    and step.plan.tool_input.get("name") == "summary.md"
                    for step in context.steps
                ):
                    artifact_paths = [
                        item.get("path")
                        for item in preprocessing.get("artifacts", [])
                        if isinstance(item, dict) and isinstance(item.get("path"), str)
                    ]
                    report = [
                        "# 连续 EEG 预处理摘要",
                        "",
                        "已生成 `continuous-qc-v1` 派生数据版本。自动坏通道处理和 QC 图是处理观察，"
                        "不是脑区、伪迹来源或科学效应的结论。",
                        "",
                        "## 受控产物",
                        "",
                        *(f"- `{path}`" for path in artifact_paths),
                        "",
                        "## 限制",
                        "",
                        "- 未执行 ASR、时间窗剔除、ICA、epoch、ERP 或时频分析。",
                    ]
                    return PlannerDecision(
                        reasoning_summary="将成功预处理 Observation 引用为受控 Markdown 摘要。",
                        action=PlanAction.TOOL,
                        tool_name="write_markdown_report",
                        tool_input={
                            "name": "summary.md",
                            "content": "\n".join(report) + "\n",
                            "description": "Mock 生成的连续 EEG 预处理摘要",
                        },
                        expected_observation="生成引用派生产物的 Markdown 摘要。",
                        risk_level=RiskLevel.MEDIUM,
                    )
                return PlannerDecision(
                    reasoning_summary="连续 EEG 预处理和其引用摘要均已完成。",
                    action=PlanAction.FINISH,
                    final_response="连续 EEG 预处理已完成；请下载并审阅派生数据集与 QC Artifact。",
                    expected_observation="Verifier 确认预处理 Run 完成。",
                    risk_level=RiskLevel.LOW,
                )

        result_table = next(
            (
                file
                for file in context.files
                if file.original_name.lower().endswith((".csv", ".tsv", ".xlsx", ".json"))
            ),
            None,
        )
        if result_table is not None and "parse_result_table" not in tool_names:
            return PlannerDecision(
                reasoning_summary="将用户提供的统计结果标准化为证据事实。",
                action=PlanAction.TOOL,
                tool_name="parse_result_table",
                tool_input={"path": result_table.relative_path},
                expected_observation="生成标准化统计事实和 JSON Artifact。",
                risk_level=RiskLevel.LOW,
            )

        if not any(
            step.plan.tool_name == "write_artifact"
            and step.plan.tool_input.get("name") == "analysis_notes.md"
            for step in context.steps
        ):
            return PlannerDecision(
                reasoning_summary="记录一份可审计的初始分析说明，以验证产物写入权限。",
                action=PlanAction.TOOL,
                tool_name="write_artifact",
                tool_input={
                    "name": "analysis_notes.md",
                    "content": f"# 初始分析说明\n\nRun 目标：{context.run.goal.goal}\n",
                    "description": "Mock 模型生成的初始分析说明",
                },
                expected_observation="创建初始 Markdown 产物。",
                risk_level=RiskLevel.MEDIUM,
            )

        answered = [
            request
            for request in context.user_requests
            if request.status is UserInputStatus.ANSWERED
        ]
        if not answered:
            return PlannerDecision(
                reasoning_summary="在形成最终摘要前需要用户补充期望的分析重点。",
                action=PlanAction.ASK_USER,
                question="请补充本次演示最希望强调的分析重点。",
                expected_observation="获得用户补充信息。",
                risk_level=RiskLevel.LOW,
            )

        if "evidence-bounded-interpretation" in catalog and (
            "evidence-bounded-interpretation" not in active_skills
        ):
            return PlannerDecision(
                reasoning_summary="激活证据约束，避免把演示信息误写成科学结论。",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="evidence-bounded-interpretation",
                risk_level=RiskLevel.LOW,
            )

        if "markdown-report-authoring" in catalog and (
            "markdown-report-authoring" not in active_skills
        ):
            return PlannerDecision(
                reasoning_summary="激活 Markdown 报告规范以生成最终产物。",
                action=PlanAction.ACTIVATE_SKILL,
                skill_name="markdown-report-authoring",
                risk_level=RiskLevel.LOW,
            )

        if not any(
            step.plan.tool_name == "write_markdown_report"
            and step.plan.tool_input.get("name") == "summary.md"
            for step in context.steps
        ):
            answer = answered[-1].answer or "未提供"
            summary = {
                "goal": context.run.goal.goal,
                "audience": context.run.goal.audience,
                "focus": answer,
                "files": [file.original_name for file in context.files],
                "note": "这是 harness 的 Mock 演示产物，不代表真实 EEG 分析。",
            }
            return PlannerDecision(
                reasoning_summary="材料与用户补充信息已齐全，可以生成演示摘要。",
                action=PlanAction.TOOL,
                tool_name="write_markdown_report",
                tool_input={
                    "name": "summary.md",
                    "content": "# Harness 演示摘要\n\n```json\n"
                    + json.dumps(summary, ensure_ascii=False, indent=2)
                    + "\n```\n",
                    "description": "Mock 模型生成的最终演示摘要",
                },
                expected_observation="生成最终 Markdown 演示产物。",
                risk_level=RiskLevel.MEDIUM,
            )

        return PlannerDecision(
            reasoning_summary="演示所需步骤和产物均已完成。",
            action=PlanAction.FINISH,
            final_response="Harness 演示已完成，产物 summary.md 已生成。",
            expected_observation="Verifier 确认 Run 完成。",
            risk_level=RiskLevel.LOW,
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
                reasoning_summary="Planner 已提交最终响应，演示产物已在先前步骤生成。",
                final_response=decision.final_response,
            )
        if observation and observation.status is ObservationStatus.ERROR:
            return VerificationDecision(
                status=VerificationStatus.CONTINUE,
                reasoning_summary="工具失败，允许 Planner 根据结构化错误更换策略。",
                missing_requirements=[observation.message or "工具执行失败"],
            )
        return VerificationDecision(
            status=VerificationStatus.CONTINUE,
            reasoning_summary="当前步骤有效推进 Run，但尚未达到完成条件。",
        )

    async def close(self) -> None:
        return None
