"""Create the qwen3.6-plus profile and run sub03 to the first scientific gate."""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings
from eeg_agent.models.openai_compatible import OpenAICompatibleModelClient

EVENT_MAPPING = (
    "11=提示词，12=注视，21=正确UI，22=语义错误，23=属性错误，"
    "24=结构错误，25=信息缺失，201=正确反应，202=错误反应。"
)


def main() -> None:
    settings = get_settings()
    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container
        profiles = client.portal.call(container.model_profiles.list_profiles)
        qwen = next((item for item in profiles if item.model == "qwen3.6-plus"), None)
        if qwen is None:
            source = next((item for item in profiles if item.has_api_key), None)
            if source is None:
                raise RuntimeError("No local credential-bearing model profile is available")
            qwen = client.portal.call(
                partial(
                    container.model_profiles.create,
                    name="qwen3.6-plus",
                    base_url=source.base_url,
                    model="qwen3.6-plus",
                    api_key=source.api_key,
                    temperature=0.2,
                    max_tokens=16_000,
                    timeout_seconds=180,
                    retries=3,
                    input_modalities={"text", "image"},
                ),
            )
            print(f"created_profile={qwen.profile_id}")
        else:
            print(f"reused_profile={qwen.profile_id}")

        probe = OpenAICompatibleModelClient(
            base_url=qwen.base_url,
            api_key=qwen.api_key,
            model=qwen.model,
            temperature=qwen.temperature,
            max_tokens=qwen.max_tokens,
            timeout_seconds=qwen.timeout_seconds,
            retries=qwen.retries,
        )
        try:
            models = client.portal.call(probe.list_models)
            print(f"model_catalog_count={len(models)}")
            print(f"qwen3.6-plus_available={'qwen3.6-plus' in models}")
            result = client.portal.call(partial(probe.test_connection, require_vision=True))
            print(
                "vision_test="
                f"{result.vision_verified};model={result.model};latency_ms={result.latency_ms}"
            )
        finally:
            client.portal.call(probe.close)

        qwen = client.portal.call(
            container.model_profiles.mark_verified,
            qwen.profile_id,
            set(result.tested_modalities),
        )
        client.portal.call(container.model_profiles.set_active, qwen.profile_id)
        client.portal.call(container.model.activate, qwen)

        created = client.post(
            "/api/runs",
            json={
                "goal": (
                    "使用完整分阶段 EEG 工作台分析 data/sub03 的两段 BrainVision 数据。"
                    f"实验报告确认事件语义：{EVENT_MAPPING}"
                    "第一段报告裁剪证据为样本422628，但必须由事件完整性重新验证；"
                    "第二段全保留。先检查两个数据包，再提出裁剪、排序、合并方案，"
                    "并在 recording 科学审阅门禁暂停，不得自动批准。后续目标包括"
                    "数据驱动滤波、TP9/TP10参考评估、坏通道候选、ICA/ICLabel、"
                    "epoch、行为、ERP、拓扑、ERSP/ITC、bootstrap和探索性置换，"
                    "最终生成完整可追溯数据包。"
                ),
                "audience": "EEG 研究人员与课程项目评审",
                "max_turns": 100,
                "permission_mode": "auto",
                "constraints": {
                    "language": "zh-CN",
                    "evidence_mode": "required",
                    "avoid_overclaiming": True,
                },
            },
        )
        created.raise_for_status()
        run_id = created.json()["run"]["run_id"]
        print(f"run_id={run_id}")

        data_dir = Path("data/sub03")
        for name in (
            "sub03.vhdr",
            "sub03.eeg",
            "sub03.vmrk",
            "sub03-3trial.vhdr",
            "sub03-3trial.eeg",
            "sub03-3trial.vmrk",
        ):
            with (data_dir / name).open("rb") as handle:
                upload = UploadFile(filename=name, file=handle)
                client.portal.call(container.uploads.save, run_id, upload)
        print("uploaded_files=6")

        response = client.post(f"/api/runs/{run_id}/continue", json={})
        response.raise_for_status()
        deadline = time.monotonic() + 1_800
        last_status = ""
        while time.monotonic() < deadline:
            detail_response = client.get(f"/api/runs/{run_id}")
            detail_response.raise_for_status()
            detail = detail_response.json()
            status = detail["run"]["status"]
            if status != last_status:
                print(f"status={status};steps={len(detail['steps'])}")
                last_status = status
            pending_reviews = [item for item in detail["reviews"] if item["status"] == "pending"]
            if status == "need_user_input" and pending_reviews:
                review = pending_reviews[-1]
                print(f"pending_review={review['review_id']};kind={review['kind']}")
                print(f"proposal_hash={review['proposal_hash']}")
                print(f"proposal={review['proposal']}")
                return
            if status in {
                "completed",
                "failed",
                "cancelled",
                "max_turns_reached",
            }:
                raise RuntimeError(
                    f"Run stopped before first review: {status}: {detail['run'].get('error')}"
                )
            time.sleep(1)
        raise TimeoutError("sub03 run did not reach the first scientific review in 30 minutes")


if __name__ == "__main__":
    main()
