"""Approve one scientific review and advance the formal sub03 run to the next gate."""

from __future__ import annotations

import argparse
import time

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--review-id", required=True)
    parser.add_argument("--proposal-hash", required=True)
    parser.add_argument("--decision", choices=("approve", "reject"), default="approve")
    parser.add_argument("--selected-candidate", action="append", default=[])
    parser.add_argument("--grant-vision", action="store_true")
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--until-terminal", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7_200)
    args = parser.parse_args()

    app = create_app(get_settings())
    with TestClient(app) as client:
        if args.grant_vision:
            catalog = client.get("/api/model-profiles")
            catalog.raise_for_status()
            profile_id = catalog.json()["active_profile_id"]
            if not profile_id:
                raise RuntimeError("No active model profile is available for visual consent")
            consent = client.post(
                f"/api/runs/{args.run_id}/vision-consent",
                json={"profile_id": profile_id, "source_kinds": ["artifact"]},
            )
            consent.raise_for_status()
            print(f"vision_consent=granted;profile_id={profile_id};source=artifact")

        if args.resume_only:
            detail = client.get(f"/api/runs/{args.run_id}")
            detail.raise_for_status()
            review = next(
                item for item in detail.json()["reviews"] if item["review_id"] == args.review_id
            )
            if review["status"] != "approved" or review["proposal_hash"] != args.proposal_hash:
                raise RuntimeError("Resume review is not the expected approved proposal")
            review_kind = review["kind"]
            resumed = client.post(f"/api/runs/{args.run_id}/continue", json={})
            resumed.raise_for_status()
            print(f"resumed_run={args.run_id};from=failed")
        else:
            approved = client.post(
                f"/api/runs/{args.run_id}/reviews/{args.review_id}",
                json={
                    "decision": args.decision,
                    "proposal_hash": args.proposal_hash,
                    "selected_candidate_ids": (
                        args.selected_candidate if args.decision == "approve" else []
                    ),
                    "config_overrides": {},
                    "feedback": (
                        "用户授权依据数据证据批准该阶段方案。"
                        if args.decision == "approve"
                        else "事件范围违反已确认方案；仅允许 UI 事件 21-25。"
                    ),
                },
            )
            approved.raise_for_status()
            review_kind = approved.json()["kind"]
            print(
                f"approved_review={args.review_id};"
                f"proposal_hash={args.proposal_hash};status={approved.json()['status']}"
            )

        deadline = time.monotonic() + args.timeout_seconds
        last_state = ""
        approved_permissions: set[str] = set()
        while time.monotonic() < deadline:
            detail_response = client.get(f"/api/runs/{args.run_id}")
            detail_response.raise_for_status()
            detail = detail_response.json()
            run_status = detail["run"]["status"]
            state = f"{run_status}:{len(detail['steps'])}:{len(detail['artifacts'])}"
            if state != last_state:
                print(f"state={state}")
                last_state = state

            permission = detail.get("pending_permission")
            if run_status == "need_permission" and permission is not None:
                tool_name = permission["tool_name"]
                tool_input = permission["tool_input"]
                allowed_tools = {
                    "recording": {"apply_recording_plan", "inspect_eeg_bundle"},
                    "continuous": {
                        "apply_continuous_preprocessing",
                        "fit_ica",
                        "inspect_eeg_bundle",
                    },
                    "ica": {
                        "apply_ica_decision",
                        "propose_epochs",
                        "inspect_eeg_bundle",
                    },
                    "epoch": {
                        "apply_epoch_decision",
                        "propose_epochs",
                        "analyze_behavior",
                        "analyze_erp",
                        "analyze_tfr",
                        "assemble_analysis_bundle",
                        "inspect_eeg_bundle",
                    },
                }[review_kind]
                allowed = tool_name in allowed_tools
                if tool_name.startswith("apply_") and "review_id" in tool_input:
                    allowed = (
                        tool_input.get("review_id") == args.review_id
                        and tool_input.get("proposal_hash") == args.proposal_hash
                    )
                if tool_name == "inspect_eeg_bundle":
                    allowed = allowed and str(tool_input.get("path", "")).startswith("artifacts/")
                if not allowed:
                    raise RuntimeError(f"Refusing unapproved permission: {tool_name} {tool_input}")
                request_id = permission["request_id"]
                if request_id not in approved_permissions:
                    response = client.post(
                        f"/api/permissions/{request_id}",
                        json={"decision": "approve", "scope": "once"},
                    )
                    response.raise_for_status()
                    approved_permissions.add(request_id)
                    print(f"approved_permission={request_id};tool={tool_name}")
                time.sleep(0.5)
                continue

            pending_reviews = [item for item in detail["reviews"] if item["status"] == "pending"]
            if run_status == "need_user_input" and pending_reviews:
                review = pending_reviews[-1]
                if review["review_id"] == args.review_id:
                    time.sleep(0.5)
                    continue
                print(
                    f"next_review={review['review_id']};kind={review['kind']};"
                    f"proposal_hash={review['proposal_hash']}"
                )
                print(f"proposal={review['proposal']}")
                return

            if run_status == "need_user_input" and detail.get("pending_user_input"):
                pending = detail["pending_user_input"]
                if not args.until_terminal:
                    raise RuntimeError(
                        f"Run requested unexpected free-form input: {pending['question']}"
                    )
                response = client.post(
                    f"/api/runs/{args.run_id}/input",
                    json={
                        "request_id": pending["request_id"],
                        "answer": (
                            "使用实验报告已确认的事件语义和已批准的数据驱动配置继续；"
                            "不得猜测未知语义或越过证据边界。"
                        ),
                    },
                )
                response.raise_for_status()
                print(f"answered_user_input={pending['request_id']}")
                time.sleep(0.5)
                continue
            if run_status in {
                "completed",
                "failed",
                "cancelled",
                "max_turns_reached",
            }:
                if args.until_terminal and run_status == "completed":
                    print("run_completed=true")
                    return
                raise RuntimeError(
                    f"Run stopped before the next review: {run_status}: "
                    f"{detail['run'].get('error')}"
                )
            time.sleep(1)
        raise TimeoutError("Run did not reach the next scientific review before timeout")


if __name__ == "__main__":
    main()
