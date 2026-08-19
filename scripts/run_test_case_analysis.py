"""Run the complete API-controlled EEG workflow for each checked-in fixture."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import Settings

ROOT = Path(__file__).resolve().parents[1]
CASES = [ROOT / "测试用例及结果" / "01eeglab_sample_data"]


def main() -> None:
    settings = Settings(data_dir=ROOT / ".data" / "test-case-runs", model_provider="mock")
    transcript: dict[str, object] = {"settings": "mock planner + configured MATLAB", "cases": {}}
    with TestClient(create_app(settings)) as client:
        for case in CASES:
            files = sorted((case / "data").iterdir())
            detail = client.post(
                "/api/runs",
                json={
                    "goal": "完成连续 EEG 预处理并生成 QC 报告",
                    "constraints": {"paradigm_id": "sub03-ui"},
                },
            )
            detail.raise_for_status()
            run_id = detail.json()["run"]["run_id"]
            uploaded = []
            for path in files:
                response = client.post(
                    f"/api/runs/{run_id}/uploads",
                    files={"files": (path.name, path.read_bytes(), "application/octet-stream")},
                )
                response.raise_for_status()
                uploaded.extend(response.json()["files"])
            events: list[dict[str, object]] = []
            response = client.post(f"/api/runs/{run_id}/continue", json={"max_steps": 1})
            response.raise_for_status()
            for _ in range(160):
                state = client.get(f"/api/runs/{run_id}").json()
                events.append(
                    {"status": state["run"]["status"], "turn": state["run"]["turn_count"]}
                )
                status = state["run"]["status"]
                if status in {"completed", "failed", "cancelled"}:
                    break
                if status == "need_permission" and state.get("pending_permission"):
                    pending = state["pending_permission"]
                    client.post(
                        f"/api/permissions/{pending['request_id']}",
                        json={"decision": "approve", "scope": "run"},
                    ).raise_for_status()
                elif status == "need_user_input" and state.get("reviews"):
                    pending_reviews = [
                        item for item in state["reviews"] if item["status"] == "pending"
                    ]
                    if pending_reviews:
                        review = pending_reviews[-1]
                        client.post(
                            f"/api/runs/{run_id}/reviews/{review['review_id']}",
                            json={
                                "decision": "approve",
                                "proposal_hash": review["proposal_hash"],
                                "selected_candidate_ids": [],
                                "config_overrides": {},
                            },
                        ).raise_for_status()
                elif status == "need_user_input" and state.get("pending_user_input"):
                    pending = state["pending_user_input"]
                    client.post(
                        f"/api/runs/{run_id}/input",
                        json={"request_id": pending["request_id"], "answer": "default"},
                    ).raise_for_status()
                elif status == "interrupted":
                    client.post(
                        f"/api/runs/{run_id}/continue", json={"max_steps": 1}
                    ).raise_for_status()
                else:
                    time.sleep(0.2)
            final = client.get(f"/api/runs/{run_id}").json()
            artifacts = client.get(f"/api/runs/{run_id}/artifacts").json()
            result = {
                "run_id": run_id,
                "uploaded": uploaded,
                "events": events,
                "final": final,
                "artifacts": artifacts,
            }
            output = case / "result" / run_id
            output.mkdir(parents=True, exist_ok=True)
            (output / "eeg_agent_analysis_result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            run_workspace = settings.runs_dir / run_id
            for folder in ("artifacts", "staging"):
                source = run_workspace / folder
                if source.is_dir():
                    shutil.copytree(source, output / folder, dirs_exist_ok=True)
            transcript["cases"][case.name] = result  # type: ignore[index]
    (ROOT / "测试用例及结果" / "eeg_agent_analysis_transcript.json").write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
