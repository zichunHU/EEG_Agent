"""Assemble and complete the formal sub03 EEG Agent run."""

from __future__ import annotations

import argparse
import time

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.domain import PlanAction, PlannerDecision, RiskLevel
from eeg_agent.models import MockModelClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--dataset-version-id",
        default="version_af26e1cd266746079390516a2f499148",
    )
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    superseded = [
        "artifacts/sub03_eeg_analysis_report.md",
        "artifacts/qwen_final_analysis_report.md",
        "artifacts/qwen_final_report_result.json",
        "artifacts/epoch_propose_config.json",
        "artifacts/epoch_propose_result.json",
        "artifacts/epoch_candidates.png",
        "artifacts/epoch_apply_config.json",
        "artifacts/epoch_apply_result.json",
        "artifacts/epochs_erp_clean.set",
        "artifacts/epochs_erp_clean.fdt",
        "artifacts/epochs_tfr_clean.set",
        "artifacts/epochs_tfr_clean.fdt",
    ]
    decisions = [
        PlannerDecision(
            reasoning_summary=(
                "Assemble the final immutable dataset version, corrected qwen multimodal "
                "narrative, claim bindings, decisions, figures and SHA-256 manifest."
            ),
            action=PlanAction.TOOL,
            tool_name="assemble_analysis_bundle",
            tool_input={
                "dataset_version_id": args.dataset_version_id,
                "title": "sub03 单被试 EEG 完整分析报告",
                "narrative_report_path": "artifacts/qwen_final_analysis_report_v2.md",
                "narrative_result_path": "artifacts/qwen_final_report_result_v2.json",
                "superseded_artifact_paths": superseded,
            },
            risk_level=RiskLevel.MEDIUM,
        ),
        PlannerDecision(
            reasoning_summary=(
                "All approved stages, analyses, multimodal reporting and atomic bundle "
                "publication are complete."
            ),
            action=PlanAction.FINISH,
            final_response=(
                "data/sub03 完整分阶段 EEG 分析已完成；最终报告、SET/FDT、行为/ERP/TFR "
                "结果、视觉证据、审阅记录、bindings 与 SHA-256 manifest 均已发布。"
            ),
            risk_level=RiskLevel.LOW,
        ),
    ]
    app = create_app(get_settings(), MockModelClient(decisions))
    with TestClient(app) as api:
        response = api.post(
            f"/api/runs/{args.run_id}/continue",
            json={"max_steps": len(decisions)},
        )
        response.raise_for_status()
        deadline = time.monotonic() + args.timeout_seconds
        required = {
            "artifacts/report.md",
            "artifacts/report_bindings.json",
            "artifacts/review_decisions.json",
            "artifacts/dataset_versions.json",
            "artifacts/manifest.json",
        }
        while time.monotonic() < deadline:
            detail = api.get(f"/api/runs/{args.run_id}").json()
            status = detail["run"]["status"]
            if status == "completed":
                paths = {item["relative_path"] for item in detail["artifacts"]}
                if not required <= paths:
                    raise RuntimeError("Completed run is missing final bundle artifacts")
                print(
                    f"run_completed=true;artifacts={len(detail['artifacts'])};"
                    f"versions={len(detail['dataset_versions'])};"
                    f"reviews={len(detail['reviews'])}",
                    flush=True,
                )
                return
            if status in {"failed", "cancelled", "max_turns_reached"}:
                raise RuntimeError(
                    f"Final bundle stopped: {status}: {detail['run'].get('error')}"
                )
            time.sleep(0.5)
    raise TimeoutError("Final bundle did not complete before timeout")


if __name__ == "__main__":
    main()
