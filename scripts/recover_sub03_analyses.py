"""Run the three approved post-epoch analyses on the formal sub03 run."""

from __future__ import annotations

import argparse
import time

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.domain import PlanAction, PlannerDecision, RiskLevel
from eeg_agent.models import MockModelClient


def _tool_decision(name: str, tool_input: dict[str, object], rationale: str) -> PlannerDecision:
    return PlannerDecision(
        reasoning_summary=rationale,
        action=PlanAction.TOOL,
        tool_name=name,
        tool_input=tool_input,
        risk_level=RiskLevel.MEDIUM,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epoch-stem", default="e2a83c85")
    parser.add_argument("--timeout-seconds", type=int, default=10_800)
    parser.add_argument("--tfr-only", action="store_true")
    args = parser.parse_args()

    decisions = [
        _tool_decision(
            "analyze_behavior",
            {
                "path": "artifacts/ica_clean.set",
                "bootstrap_iterations": 2_000,
                "random_seed": 20260604,
            },
            (
                "Pair each confirmed UI event with the first 201/202 response before the next "
                "UI event or boundary, then calculate condition-level behavioral summaries."
            ),
        ),
        _tool_decision(
            "analyze_erp",
            {
                "path": f"artifacts/epochs_erp_clean_{args.epoch_stem}.set",
                "bootstrap_iterations": 2_000,
                "permutation_iterations": 5_000,
                "random_seed": 20260604,
            },
            (
                "Compute the predefined single-subject ERP ROI/windows, effect sizes, bootstrap "
                "intervals, exploratory permutations and figures from the approved clean epochs."
            ),
        ),
        _tool_decision(
            "analyze_tfr",
            {
                "path": f"artifacts/epochs_tfr_clean_{args.epoch_stem}.set",
                "channels": ["Fz", "Pz", "Oz"],
                "event_types": ["21", "22", "23", "24", "25"],
                "frequency_hz": [3.0, 30.0],
                "baseline_ms": [-500.0, -100.0],
            },
            (
                "Use EEGLAB newtimef for confirmed conditions at Fz, Pz and Oz, retaining full "
                "ERSP/ITC structures plus theta and alpha summaries."
            ),
        ),
    ]
    if args.tfr_only:
        decisions = decisions[-1:]
    app = create_app(get_settings(), MockModelClient(decisions))
    with TestClient(app) as client:
        response = client.post(
            f"/api/runs/{args.run_id}/continue",
            json={"max_steps": len(decisions)},
        )
        response.raise_for_status()
        deadline = time.monotonic() + args.timeout_seconds
        last_state = ""
        while time.monotonic() < deadline:
            detail_response = client.get(f"/api/runs/{args.run_id}")
            detail_response.raise_for_status()
            detail = detail_response.json()
            status = detail["run"]["status"]
            state = f"{status}:{len(detail['steps'])}:{len(detail['artifacts'])}"
            if state != last_state:
                print(f"state={state}", flush=True)
                last_state = state
            if status == "interrupted":
                recent_steps = detail["steps"][-len(decisions) :]
                observations = [
                    step.get("observation")
                    for step in recent_steps
                    if step.get("observation")
                ]
                failed = [
                    item for item in observations if item.get("status") != "success"
                ]
                if failed:
                    raise RuntimeError(f"Post-epoch analysis failed: {failed}")
                tools = [step.get("tool_name") for step in recent_steps]
                expected_tools = [decision.tool_name for decision in decisions]
                if tools != expected_tools:
                    raise RuntimeError(f"Unexpected final analysis steps: {tools}")
                print(
                    f"analyses_complete=true;artifacts={len(detail['artifacts'])}",
                    flush=True,
                )
                return
            if status in {"failed", "cancelled", "max_turns_reached", "completed"}:
                raise RuntimeError(
                    f"Analysis run stopped: {status}: {detail['run'].get('error')}"
                )
            time.sleep(1)
        raise TimeoutError("Post-epoch analyses did not finish before timeout")


if __name__ == "__main__":
    main()
