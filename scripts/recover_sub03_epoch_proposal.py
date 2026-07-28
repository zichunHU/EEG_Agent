"""Run one deterministic, fully audited epoch-proposal step after planner recovery."""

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
    parser.add_argument("--parent-version-id", required=True)
    args = parser.parse_args()

    decision = PlannerDecision(
        reasoning_summary=(
            "Deterministic recovery after a transient MATLAB native crash: retry the corrected "
            "confirmed UI-only epoch proposal from the immutable ICA_CLEAN version."
        ),
        action=PlanAction.TOOL,
        tool_name="propose_epochs",
        tool_input={
            "path": "artifacts/ica_clean.set",
            "parent_version_id": args.parent_version_id,
            "event_types": ["S 21", "S 22", "S 23", "S 24", "S 25"],
            "epoch_window_seconds": [-0.2, 1.0],
            "baseline_ms": [-200.0, 0.0],
            "amplitude_threshold_uv": 150.0,
            "joint_probability_z": 5.0,
        },
        risk_level=RiskLevel.LOW,
    )
    app = create_app(get_settings(), MockModelClient([decision]))
    with TestClient(app) as client:
        response = client.post(f"/api/runs/{args.run_id}/continue", json={"max_steps": 1})
        response.raise_for_status()
        deadline = time.monotonic() + 1_800
        while time.monotonic() < deadline:
            detail = client.get(f"/api/runs/{args.run_id}").json()
            pending = [item for item in detail["reviews"] if item["status"] == "pending"]
            if detail["run"]["status"] == "need_user_input" and pending:
                review = pending[-1]
                print(
                    f"review_id={review['review_id']};kind={review['kind']};"
                    f"proposal_hash={review['proposal_hash']};"
                    f"candidate_count={len(review['candidate_ids'])}"
                )
                return
            if detail["run"]["status"] in {
                "failed",
                "cancelled",
                "max_turns_reached",
                "completed",
            }:
                raise RuntimeError(
                    f"Recovery stopped: {detail['run']['status']}: {detail['run'].get('error')}"
                )
            time.sleep(1)
        raise TimeoutError("Epoch recovery did not reach its review gate")


if __name__ == "__main__":
    main()
