"""Deterministic completion gates for evidence-grounded runs."""

from __future__ import annotations

from dataclasses import dataclass

from eeg_agent.domain import EvidenceMode, ReportFormat, RunRecord
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceManager


@dataclass(frozen=True, slots=True)
class AcceptanceResult:
    accepted: bool
    gaps: list[str]


class RunAcceptance:
    def __init__(self, repository: Repository, workspace: WorkspaceManager) -> None:
        self.repository = repository
        self.workspace = workspace

    async def evaluate(self, run: RunRecord) -> AcceptanceResult:
        artifacts = await self.repository.list_artifacts(run.run_id)
        paths = {artifact.relative_path for artifact in artifacts}
        gaps: list[str] = []
        if not any(path.endswith(".md") for path in paths):
            gaps.append("A Markdown report artifact is required")
        if run.goal.constraints.evidence_mode is EvidenceMode.REQUIRED:
            if not any("evidence" in path.casefold() and path.endswith(".json") for path in paths):
                gaps.append("An Evidence Artifact is required when evidence is required")
            if "artifacts/report_bindings.json" not in paths:
                gaps.append("report_bindings.json is required when evidence is used")
        if run.goal.constraints.report_format is ReportFormat.PDF and not any(
            path.endswith(".pdf") for path in paths
        ):
            gaps.append("A PDF report artifact is required")
        return AcceptanceResult(accepted=not gaps, gaps=gaps)
