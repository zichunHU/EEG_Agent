"""Approve and apply the evidence-selected sub03 epoch decision deterministically."""

from __future__ import annotations

import argparse
import time
from functools import partial

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.domain import (
    PlanAction,
    PlannerDecision,
    ReviewDecisionInput,
    RiskLevel,
    RunStatus,
)
from eeg_agent.models import MockModelClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--review-id", required=True)
    parser.add_argument("--proposal-hash", required=True)
    parser.add_argument("--parent-version-id", required=True)
    parser.add_argument("--selected-candidate", action="append", default=[])
    args = parser.parse_args()

    decision = PlannerDecision(
        reasoning_summary=(
            "Apply the delegated evidence-based epoch review exactly: exclude only the approved "
            "objective candidates and create separate ERP and wide-window TFR datasets."
        ),
        action=PlanAction.TOOL,
        tool_name="apply_epoch_decision",
        tool_input={
            "path": "artifacts/ica_clean.set",
            "parent_version_id": args.parent_version_id,
            "review_id": args.review_id,
            "proposal_hash": args.proposal_hash,
            "tfr_window_seconds": [-1.0, 1.5],
        },
        risk_level=RiskLevel.MEDIUM,
    )
    app = create_app(get_settings(), MockModelClient([decision]))
    with TestClient(app) as client:
        container = app.state.container
        review = client.portal.call(container.repository.get_review, args.review_id)
        if review.status.value == "pending":
            client.portal.call(
                container.repository.decide_review,
                args.review_id,
                ReviewDecisionInput(
                    decision="approve",
                    proposal_hash=args.proposal_hash,
                    selected_candidate_ids=args.selected_candidate,
                    feedback=("用户已委托 Codex 按客观指标与 QC 图判断；批准全部 24 个候选。"),
                ),
            )
        elif (
            review.status.value != "approved"
            or review.proposal_hash != args.proposal_hash
            or review.selected_candidate_ids != args.selected_candidate
        ):
            raise RuntimeError("Existing epoch decision differs from requested recovery")
        run = client.portal.call(container.repository.get_run, args.run_id)
        if run.status is RunStatus.NEED_USER_INPUT:
            client.portal.call(
                partial(
                    container.repository.set_run_status,
                    args.run_id,
                    RunStatus.INTERRUPTED,
                    reason="delegated_epoch_review_ready",
                    expected={RunStatus.NEED_USER_INPUT},
                )
            )
        elif run.status is not RunStatus.INTERRUPTED:
            raise RuntimeError(f"Run cannot apply epoch decision from {run.status}")
        response = client.post(f"/api/runs/{args.run_id}/continue", json={"max_steps": 1})
        response.raise_for_status()
        deadline = time.monotonic() + 1_800
        while time.monotonic() < deadline:
            detail = client.get(f"/api/runs/{args.run_id}").json()
            if detail["run"]["status"] == "interrupted":
                versions = [
                    item for item in detail["dataset_versions"] if item["stage"] == "epoched"
                ]
                if not versions:
                    raise RuntimeError("Epoch apply interrupted without an epoched version")
                version = versions[-1]
                print(
                    f"epoched_version={version['version_id']};"
                    f"artifacts={len(version['artifacts'])};"
                    f"metadata={version['metadata']}"
                )
                return
            if detail["run"]["status"] in {
                "failed",
                "cancelled",
                "max_turns_reached",
                "completed",
            }:
                raise RuntimeError(
                    f"Epoch apply stopped: {detail['run']['status']}: {detail['run'].get('error')}"
                )
            time.sleep(1)
        raise TimeoutError("Epoch apply did not finish before timeout")


if __name__ == "__main__":
    main()
