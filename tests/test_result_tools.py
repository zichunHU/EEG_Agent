from pathlib import Path

import pytest

from eeg_agent.domain import PlanAction, PlannerDecision, RunGoal
from eeg_agent.storage import Repository
from eeg_agent.tools import ParseResultTableTool, ToolContext, ToolExecutor, ToolRegistry
from eeg_agent.workspace import WorkspaceManager


@pytest.mark.asyncio
async def test_result_table_requires_skill_and_creates_grounded_json(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "runs.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="解释 N2 统计结果"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    table = workspace.upload_path(run.run_id, "n2.csv")
    table.write_text(
        "比较,成分,时间窗,通道/ROI,均值差,p值,Cohen d,是否显著\n"
        "不一致 vs 一致,N2,200-350 ms,FCz,-2.4,< .001,-0.82,显著\n",
        encoding="utf-8",
    )
    plan = PlannerDecision(
        reasoning_summary="Parse the uploaded results.",
        action=PlanAction.TOOL,
        tool_name="parse_result_table",
        tool_input={"path": "uploads/n2.csv"},
    )
    step = await repository.create_step(run.run_id, plan)
    executor = ToolExecutor(ToolRegistry([ParseResultTableTool()]))
    context = ToolContext(run.run_id, step.step_id, repository, workspace)

    blocked = await executor.execute("parse_result_table", plan.tool_input, context)
    assert blocked.error_code == "skill_required"

    await repository.activate_skill(run.run_id, "input-triage")
    result = await executor.execute("parse_result_table", plan.tool_input, context)

    assert result.status.value == "success"
    fact = result.content["statistical_facts"][0]
    assert fact == {
        "row": 0,
        "conditions": ["不一致", "一致"],
        "component": "N2",
        "time_window_ms": [200.0, 350.0],
        "channel_or_roi": ["FCz"],
        "difference": -2.4,
        "difference_direction": "不一致 < 一致",
        "p_value": 0.001,
        "p_operator": "<",
        "effect_size": {"type": "cohen_d", "value": -0.82},
        "significant": True,
        "alpha": 0.05,
    }
    artifacts = await repository.list_artifacts(run.run_id)
    assert artifacts[0].relative_path == "artifacts/parsed_results.json"
