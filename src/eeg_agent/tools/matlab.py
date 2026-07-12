"""Audited MATLAB/EEGLAB process boundary."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from eeg_agent.domain import Artifact, PermissionLevel, ToolSpec
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput


class EegDatasetSummary(BaseModel):
    dataset_name: str
    file_format: str
    sampling_rate: float = Field(gt=0)
    channel_count: int = Field(ge=0)
    channel_names: list[str]
    point_count: int = Field(ge=0)
    trial_count: int = Field(ge=0)
    time_min_seconds: float
    time_max_seconds: float
    duration_seconds: float = Field(ge=0)
    event_count: int = Field(ge=0)
    event_types: list[str]
    declared_bad_channels: list[str]
    reference: str | None = None
    eeglab_version: str
    matlab_version: str
    warnings: list[str]
    artifact_path: str = "artifacts/eeg_dataset_summary.json"


class MatlabRunner:
    """Run one fixed, project-owned MATLAB entrypoint with paths supplied via env."""

    _batch_command = "addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); eeg_agent_inspect_from_env"

    def __init__(
        self,
        *,
        executable: Path,
        eeglab_root: Path | None,
        scripts_dir: Path,
        timeout_seconds: float = 120,
        extra_environment: dict[str, str] | None = None,
    ) -> None:
        self.executable = executable
        self.eeglab_root = eeglab_root
        self.scripts_dir = scripts_dir
        self.timeout_seconds = timeout_seconds
        self.extra_environment = extra_environment or {}

    async def inspect(self, source: Path, destination: Path) -> EegDatasetSummary:
        environment = os.environ.copy()
        environment.update(self.extra_environment)
        environment.update(
            {
                "EEG_AGENT_EEG_INPUT": str(source),
                "EEG_AGENT_EEG_OUTPUT": str(destination),
                "EEG_AGENT_EEGLAB_ROOT": str(self.eeglab_root or ""),
                "EEG_AGENT_MATLAB_SCRIPTS": str(self.scripts_dir),
            }
        )
        try:
            process = await asyncio.create_subprocess_exec(
                str(self.executable),
                "-batch",
                self._batch_command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"MATLAB executable not found: {self.executable}") from exc
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout_seconds
            )
        except TimeoutError:
            process.kill()
            await process.communicate()
            raise RuntimeError(f"MATLAB exceeded {self.timeout_seconds:g} seconds") from None
        if process.returncode != 0:
            detail = (stderr or stdout).decode("utf-8", errors="replace")[-4_000:]
            raise RuntimeError(f"MATLAB exited with code {process.returncode}: {detail}")
        output_is_regular = await asyncio.to_thread(
            lambda: destination.is_file() and not destination.is_symlink()
        )
        if not output_is_regular:
            raise RuntimeError("MATLAB completed without producing the required JSON summary")
        try:
            output_text = await asyncio.to_thread(destination.read_text, encoding="utf-8")
            return EegDatasetSummary.model_validate_json(output_text)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"MATLAB produced an invalid EEG summary: {exc}") from exc


class InspectEegDatasetInput(ToolInput):
    path: str = Field(min_length=1, max_length=500)


class InspectEegDatasetTool:
    input_model: type[BaseModel] = InspectEegDatasetInput
    output_model: type[BaseModel] = EegDatasetSummary
    spec = ToolSpec(
        name="inspect_eeg_dataset",
        description=(
            "Inspect an uploaded EEGLAB SET or BrainVision dataset with the audited "
            "project MATLAB entrypoint. The source is never modified."
        ),
        input_schema=InspectEegDatasetInput.model_json_schema(),
        output_schema=EegDatasetSummary.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        timeout_seconds=180,
        max_result_size=100_000,
        required_skill="eeglab-dataset-inspection",
    )

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = InspectEegDatasetInput.model_validate(tool_input)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        if not source.is_file() or source.is_symlink():
            raise WorkspaceError("EEG dataset does not exist or is not a regular file")
        if source.suffix.lower() not in {".set", ".vhdr"}:
            raise WorkspaceError("Only EEGLAB .set and BrainVision .vhdr inputs are supported")
        if source.suffix.lower() == ".vhdr":
            self._validate_brainvision_companions(source)

        destination = context.workspace.artifact_path(context.run_id, "eeg_dataset_summary.json")
        if destination.exists():
            raise WorkspaceError("Artifact already exists: eeg_dataset_summary.json")
        summary = await self.runner.inspect(source, destination)
        payload = destination.read_bytes()
        artifact = Artifact(
            artifact_id=f"artifact_{uuid4().hex}",
            run_id=context.run_id,
            artifact_type="json",
            relative_path="artifacts/eeg_dataset_summary.json",
            created_by_step=context.step_id,
            description="MATLAB/EEGLAB dataset inspection summary",
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            created_at=utc_now(),
        )
        await context.repository.add_artifact(artifact)
        return summary

    @staticmethod
    def _validate_brainvision_companions(header: Path) -> None:
        text = header.read_text(encoding="utf-8-sig", errors="replace")
        names: list[str] = []
        for key in ("DataFile", "MarkerFile"):
            match = re.search(rf"^{key}\s*=\s*(.+?)\s*$", text, flags=re.MULTILINE)
            if match:
                names.append(match.group(1))
        missing = [name for name in names if not (header.parent / name).is_file()]
        if len(names) != 2 or missing:
            raise ValueError(
                "BrainVision companion files are missing: "
                + ", ".join(missing or ["DataFile/MarkerFile declarations"])
            )
