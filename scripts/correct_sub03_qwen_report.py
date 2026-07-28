"""Publish evidence corrections to the immutable qwen sub03 report artifacts."""

from __future__ import annotations

import argparse
import json
import time

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.domain import PlanAction, PlannerDecision, RiskLevel
from eeg_agent.models import MockModelClient


def _write_decision(
    tool_name: str,
    name: str,
    content: str,
    description: str,
) -> PlannerDecision:
    return PlannerDecision(
        reasoning_summary=f"Publish immutable evidence correction: {description}.",
        action=PlanAction.TOOL,
        tool_name=tool_name,
        tool_input={"name": name, "content": content, "description": description},
        risk_level=RiskLevel.MEDIUM,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    settings = get_settings()
    artifact_root = settings.runs_dir / args.run_id / "artifacts"
    report_path = artifact_root / "qwen_final_analysis_report.md"
    result_path = artifact_root / "qwen_final_report_result.json"
    report = report_path.read_text(encoding="utf-8")
    result = json.loads(result_path.read_text(encoding="utf-8"))

    report = report.replace(
        (
            "原始记录包含 35 个通道，采样率 500 Hz，总时长约 2455 秒。"
            "为确保事件标记的完整性并去除尾部无效数据，记录被裁剪至第 422,628 个采样点"
        ),
        (
            "合并后的记录包含 35 个通道，采样率 500 Hz，总时长约 2455 秒。"
            "依据事件完整性检查，第一段裁剪至第 422,628 个采样点，第二段完整保留，"
            "随后合并并保留 boundary"
        ),
    )
    report = report.replace(
        "参考电极设置为通道平均参考",
        "重参考到 TP9/TP10 双乳突",
    )
    report = report.replace(
        (
            "剔除了编号为 1 和 4 的两个成分（主要对应眼电或肌电伪影），"
            "剩余 27 个成分用于重构信号"
        ),
        (
            "剔除了编号为 1 和 4 的两个眼电成分（ICLabel Eye 概率分别为 0.946 "
            "和 0.990），由 31 个成分保留 29 个用于重构信号"
        ),
    )
    report = report.replace(
        "Epoch 提取基于刺激 onset，初始提取 241 个 epochs。",
        (
            "ERP Epoch 仅基于已确认的 UI 事件 21–25（−200 至 1000 ms；"
            "基线 −200 至 0 ms），初始提取 241 个 epochs。"
        ),
    )
    report = report.replace(
        (
            "时频分析涵盖了 Fz, Pz, Oz 通道。由于未提供 TFR 的统计对比结果文件，"
            "以下仅基于提供的 ERSP/ITC 图像进行描述性观察："
        ),
        (
            "时频分析涵盖 Fz、Pz、Oz × 事件 21–25，共 15 组完整 ERSP/ITC "
            "数值结构与图片。本次 Qwen 视觉审阅选取 Fz 条件 21/22 两张代表图；"
            "未执行条件间 TFR 推断统计，因此以下仅作描述性观察："
        ),
    )
    report += (
        "\n\n> 证据复核更正：早期 `ica_apply_result.json` 的 "
        "`remaining_components=27` 是计数代码在 `pop_subcomp` 后重复减 2 所致；"
        "正确值为 31−2=29，详见 `ica_component_count_correction.json`。"
        "本 v2 报告取代 `qwen_final_analysis_report.md`。\n"
    )

    correction = {
        "field": "artifacts/ica_apply_result.json#/remaining_components",
        "historical_value": 27,
        "corrected_value": 29,
        "basis": {
            "fitted_component_count": 31,
            "removed_components": [1, 4],
            "formula": "31 - 2 = 29",
        },
        "data_impact": "none; provenance count only",
        "implementation_fix": (
            "remaining_components now reads the post-pop_subcomp ICA weight row count "
            "without subtracting selected components twice"
        ),
    }
    first_claim = result["claims"][0]
    first_claim["text"] = (
        "数据处理确认：第一段裁剪至 422,628，第二段完整保留；ICA 从 31 个成分中"
        "剔除眼电 IC1/IC4 后保留 29 个；ERP/TFR 均最终保留 217 个 epochs。"
    )
    first_claim["structured_evidence_paths"] = [
        "artifacts/recording_apply_result.json",
        "artifacts/ica_fit_result.json",
        "artifacts/ica_apply_result.json",
        "artifacts/ica_component_count_correction.json",
        "artifacts/epoch_apply_result_e2a83c85.json",
    ]
    result["markdown"] = "See artifacts/qwen_final_analysis_report_v2.md"
    result["limitations"] = [
        item
        for item in result["limitations"]
        if "TFR 分析仅提供了部分条件" not in item
    ]
    result["limitations"].append(
        "TFR 已输出 15 组结构化结果和图片，但未执行条件间推断统计；视觉结论仅作描述。"
    )
    result["correction"] = (
        "Evidence-checked v2; supersedes artifacts/qwen_final_analysis_report.md and "
        "artifacts/qwen_final_report_result.json."
    )

    decisions = [
        _write_decision(
            "write_artifact",
            "ica_component_count_correction.json",
            json.dumps(correction, ensure_ascii=False, indent=2),
            "ICA remaining-component provenance correction",
        ),
        _write_decision(
            "write_markdown_report",
            "qwen_final_analysis_report_v2.md",
            report,
            "Evidence-corrected qwen3.6-plus multimodal final EEG narrative",
        ),
        _write_decision(
            "write_artifact",
            "qwen_final_report_result_v2.json",
            json.dumps(result, ensure_ascii=False, indent=2),
            "Evidence-corrected qwen report claims and bindings",
        ),
    ]
    app = create_app(settings, MockModelClient(decisions))
    with TestClient(app) as api:
        response = api.post(
            f"/api/runs/{args.run_id}/continue",
            json={"max_steps": len(decisions)},
        )
        response.raise_for_status()
        deadline = time.monotonic() + args.timeout_seconds
        required = {
            "artifacts/ica_component_count_correction.json",
            "artifacts/qwen_final_analysis_report_v2.md",
            "artifacts/qwen_final_report_result_v2.json",
        }
        while time.monotonic() < deadline:
            detail = api.get(f"/api/runs/{args.run_id}").json()
            if detail["run"]["status"] == "interrupted":
                paths = {item["relative_path"] for item in detail["artifacts"]}
                if not required <= paths:
                    raise RuntimeError("Evidence correction artifacts were not all published")
                print("qwen_report_correction_published=true", flush=True)
                return
            if detail["run"]["status"] in {
                "failed",
                "cancelled",
                "max_turns_reached",
                "completed",
            }:
                raise RuntimeError(
                    f"Evidence correction stopped: {detail['run']['status']}"
                )
            time.sleep(0.5)
    raise TimeoutError("Evidence correction publication timed out")


if __name__ == "__main__":
    main()
