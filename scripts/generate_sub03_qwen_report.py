"""Generate and publish the final qwen3.6-plus multimodal sub03 report."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.domain import (
    EventType,
    PlanAction,
    PlannerDecision,
    RiskLevel,
    VisualEvidenceRef,
)
from eeg_agent.models import MockModelClient, OpenAICompatibleModelClient
from eeg_agent.models.base import ModelVisualInput


class BoundClaim(BaseModel):
    text: str
    structured_evidence_paths: list[str] = Field(min_length=1)
    visual_evidence_paths: list[str] = Field(default_factory=list)


class QwenFinalReport(BaseModel):
    markdown: str = Field(min_length=500)
    claims: list[BoundClaim] = Field(min_length=3)
    limitations: list[str] = Field(min_length=1)
    visual_findings: list[str] = Field(default_factory=list)


def _read_json(root: Path, relative_path: str) -> dict[str, Any]:
    payload = json.loads((root / relative_path).read_text(encoding="utf-8"))
    payload.pop("output_manifest", None)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--dataset-version-id",
        default="version_af26e1cd266746079390516a2f499148",
    )
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    settings = get_settings()
    run_root = settings.runs_dir / args.run_id

    behavior_path = "artifacts/behavior_56de2e433e_behavior_result.json"
    erp_path = "artifacts/erp_8d3914bc2b_erp_result.json"
    tfr_path = "artifacts/tfr_analyze_result.json"
    epoch_path = "artifacts/epoch_apply_result_e2a83c85.json"
    ica_path = "artifacts/ica_apply_result.json"
    recording_path = "artifacts/recording_apply_result.json"
    continuous_path = "artifacts/continuous_apply_result.json"
    structured_paths = {
        behavior_path,
        erp_path,
        tfr_path,
        epoch_path,
        ica_path,
        recording_path,
        continuous_path,
    }

    # Use the real active qwen profile, current-Run evidence and the existing vision consent.
    app = create_app(settings)
    with TestClient(app) as api:
        container = app.state.container
        active_id = container.model_profiles.active_profile_id
        if active_id is None:
            raise RuntimeError("No active model profile")
        profile = api.portal.call(container.model_profiles.get, active_id)
        if profile.model != "qwen3.6-plus" or "image" not in profile.verified_modalities:
            raise RuntimeError("The active profile is not the verified qwen3.6-plus profile")
        consent = api.portal.call(container.repository.get_vision_consent, args.run_id)
        if (
            consent is None
            or consent.profile_id != profile.profile_id
            or "artifact" not in consent.source_kinds
        ):
            raise RuntimeError("Current Run lacks artifact vision consent for qwen3.6-plus")

        artifacts = api.portal.call(container.repository.list_artifacts, args.run_id)
        artifact_by_path = {item.relative_path: item for item in artifacts}
        for path in structured_paths:
            if path not in artifact_by_path:
                raise RuntimeError(f"Missing structured report evidence: {path}")

        existing_visuals = {
            item.relative_path: item
            for item in api.portal.call(container.repository.list_visual_evidence, args.run_id)
        }
        for path in (
            "artifacts/erp_8d3914bc2b_erp_conditions.png",
            "artifacts/erp_8d3914bc2b_erp_topographies.png",
        ):
            if path in existing_visuals:
                continue
            artifact = artifact_by_path[path]
            visual = VisualEvidenceRef(
                visual_id=f"visual_{uuid4().hex}",
                run_id=args.run_id,
                source_kind="artifact",
                source_id=artifact.artifact_id,
                relative_path=artifact.relative_path,
                sha256=artifact.sha256,
                media_type="image/png",
                description=artifact.description,
                created_by_step=artifact.created_by_step,
                created_at=artifact.created_at,
            )
            api.portal.call(container.repository.add_visual_evidence, visual)

        visuals_by_path = {
            item.relative_path: item
            for item in api.portal.call(container.repository.list_visual_evidence, args.run_id)
        }
        selected_paths = [
            "artifacts/erp_8d3914bc2b_erp_conditions.png",
            "artifacts/tfr_Fz_21.png",
            "artifacts/tfr_Fz_22.png",
        ]
        selected = api.portal.call(
            container.repository.select_visual_evidence,
            args.run_id,
            [visuals_by_path[path].visual_id for path in selected_paths],
        )
        visual_inputs = []
        for visual in selected:
            path = run_root / visual.relative_path
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != visual.sha256:
                raise RuntimeError(f"Visual hash mismatch: {visual.relative_path}")
            visual_inputs.append(
                ModelVisualInput(
                    visual_id=visual.visual_id,
                    media_type=visual.media_type,
                    data_url=f"data:{visual.media_type};base64,{base64.b64encode(payload).decode()}",
                    description=visual.description,
                ).model_dump(mode="json")
            )

        behavior = _read_json(run_root, behavior_path)
        erp = _read_json(run_root, erp_path)
        tfr = _read_json(run_root, tfr_path)
        epoch = _read_json(run_root, epoch_path)
        ica = _read_json(run_root, ica_path)
        recording = _read_json(run_root, recording_path)
        continuous = _read_json(run_root, continuous_path)
        qwen = OpenAICompatibleModelClient(
            base_url=profile.base_url,
            api_key=profile.api_key,
            model=profile.model,
            temperature=profile.temperature,
            max_tokens=min(profile.max_tokens, 8_000),
            timeout_seconds=max(profile.timeout_seconds, 300.0),
            retries=min(profile.retries, 2),
        )
        system = (
            "你是 EEG 分析报告作者。依据提供的结构化结果和最多四张当前 Run 本地图像，"
            "输出严格符合 schema 的中文报告。不得补写未提供的数值或显著性；必须明确这是"
            "单被试、被试内探索，不能推广到群体。每条 claims 都必须绑定 evidence_catalog "
            "中的精确路径；视觉结论只能绑定 selected_visual_paths。Markdown 需覆盖数据版本、"
            "预处理、ICA、epoch、行为、ERP、ERSP/ITC、统计结论、限制和产物说明。必须说明"
            "第一段按事件完整性确认裁剪到 422628，最终 ERP/TFR 都为 217 epochs，IC1/IC4 "
            "经 ICLabel 与视觉证据剔除。Holm 校正若无显著结果，应明确写无显著结果，不能把"
            "未经校正趋势写成效应。旧 sub03_eeg_analysis_report.md 是不准确的中间草稿，"
            "本报告取代它。不要输出思维过程。"
        )
        payload = {
            "context": {
                "visual_inputs": visual_inputs,
                "run_id": args.run_id,
                "dataset_version_id": args.dataset_version_id,
                "processing": {
                    "recording": recording,
                    "continuous": continuous,
                    "ica": ica,
                    "epoch": epoch,
                },
                "behavior": behavior,
                "erp": erp,
                "tfr": tfr,
                "evidence_catalog": sorted(structured_paths | set(selected_paths)),
                "selected_visual_paths": selected_paths,
            },
            "output_schema": QwenFinalReport.model_json_schema(),
        }
        result = api.portal.call(
            partial(
                qwen._structured_call,
                output_type=QwenFinalReport,
                system=system,
                payload=payload,
            )
        )
        api.portal.call(qwen.close)

        allowed_visuals = set(selected_paths)
        for claim in result.claims:
            if not set(claim.structured_evidence_paths) <= structured_paths:
                raise RuntimeError("Qwen report referenced unknown structured evidence")
            if not set(claim.visual_evidence_paths) <= allowed_visuals:
                raise RuntimeError("Qwen report referenced an unauthorized visual")
        api.portal.call(
            container.repository.append_event,
            args.run_id,
            EventType.MODEL_INVOKED,
            {
                "provider": "openai_compatible",
                "model": profile.model,
                "profile_id": profile.profile_id,
                "profile_name": profile.name,
                "phase": "final_multimodal_report_authoring",
                "visual_ids": [item.visual_id for item in selected],
            },
        )

    report_json = result.model_dump(mode="json")
    report_json["markdown"] = "See artifacts/qwen_final_analysis_report.md"
    publish_decisions = [
        PlannerDecision(
            reasoning_summary=(
                "Publish the evidence-bounded qwen3.6-plus multimodal final narrative."
            ),
            action=PlanAction.TOOL,
            tool_name="write_markdown_report",
            tool_input={
                "name": "qwen_final_analysis_report.md",
                "content": result.markdown,
                "description": "qwen3.6-plus multimodal final EEG analysis narrative",
            },
            risk_level=RiskLevel.MEDIUM,
        ),
        PlannerDecision(
            reasoning_summary="Publish qwen claim-to-evidence bindings for final assembly.",
            action=PlanAction.TOOL,
            tool_name="write_artifact",
            tool_input={
                "name": "qwen_final_report_result.json",
                "content": json.dumps(report_json, ensure_ascii=False, indent=2),
                "description": "Structured qwen final report claims and evidence paths",
            },
            risk_level=RiskLevel.MEDIUM,
        ),
    ]
    publish_app = create_app(settings, MockModelClient(publish_decisions))
    with TestClient(publish_app) as api:
        response = api.post(
            f"/api/runs/{args.run_id}/continue",
            json={"max_steps": len(publish_decisions)},
        )
        response.raise_for_status()
        deadline = time.monotonic() + args.timeout_seconds
        while time.monotonic() < deadline:
            detail = api.get(f"/api/runs/{args.run_id}").json()
            if detail["run"]["status"] == "interrupted":
                paths = {item["relative_path"] for item in detail["artifacts"]}
                required = {
                    "artifacts/qwen_final_analysis_report.md",
                    "artifacts/qwen_final_report_result.json",
                }
                if not required <= paths:
                    raise RuntimeError("Qwen report publication did not produce both artifacts")
                print(
                    f"qwen_report_published=true;claims={len(result.claims)};"
                    f"visuals={len(visual_inputs)}",
                    flush=True,
                )
                return
            if detail["run"]["status"] in {
                "failed",
                "cancelled",
                "max_turns_reached",
                "completed",
            }:
                raise RuntimeError(
                    f"Qwen report publication stopped: {detail['run']['status']}"
                )
            time.sleep(0.5)
    raise TimeoutError("Qwen report publication did not finish before timeout")


if __name__ == "__main__":
    main()
