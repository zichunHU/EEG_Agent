"""Audited MATLAB/EEGLAB process boundary."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from eeg_agent.domain import Artifact, PermissionLevel, ToolSpec
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput


def clean_rawdata_version_at_least(version: str) -> bool:
    """Recognize the two Clean Rawdata versioning schemes used in the wild.

    The maintained plugin reports ``2.11`` while older installations used
    ``2.9.1``/``2.91``.  Capability checks still happen at runtime in MATLAB;
    this parser only rejects clearly older or unidentified installations.
    """

    pieces = version.split(".")
    if len(pieces) not in {2, 3} or not all(piece.isdigit() for piece in pieces):
        return False
    values = tuple(int(piece) for piece in pieces)
    if len(values) == 2:
        return values[0] > 2 or (values[0] == 2 and values[1] >= 11)
    return values >= (2, 9, 1)


def clean_rawdata_root_is_supported(root: Path | None) -> bool:
    """Return whether a plugin root contains a supported, identifiable Clean Rawdata release."""

    if root is None or not (root / "pop_clean_rawdata.m").is_file():
        return False
    entrypoint = root / "eegplugin_clean_rawdata.m"
    if not entrypoint.is_file():
        return False
    try:
        contents = entrypoint.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    match = re.search(
        r"(?m)^\s*vers\s*=\s*['\"]v?(\d+(?:\.\d+){1,2})['\"]",
        contents,
    )
    return bool(match and clean_rawdata_version_at_least(match.group(1)))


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
    channel_location_status: Literal["complete", "partial", "missing", "invalid"] = "missing"
    channels_without_valid_locations: list[str] = Field(default_factory=list)
    reference: str | None = None
    eeglab_version: str
    matlab_version: str
    warnings: list[str]
    artifact_path: str = "artifacts/eeg_dataset_summary.json"


class MatlabRunner:
    """Run one fixed, project-owned MATLAB entrypoint with paths supplied via env."""

    _batch_command = "addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); eeg_agent_inspect_from_env"
    _preprocess_batch_command = (
        "addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); eeg_agent_preprocess_continuous_from_env"
    )
    _workbench_batch_command = (
        "addpath(getenv('EEG_AGENT_MATLAB_SCRIPTS')); eeg_agent_workbench_from_env"
    )

    def __init__(
        self,
        *,
        executable: Path,
        eeglab_root: Path | None,
        scripts_dir: Path,
        clean_rawdata_root: Path | None = None,
        timeout_seconds: float = 120,
        extra_environment: dict[str, str] | None = None,
    ) -> None:
        self.executable = executable
        self.eeglab_root = eeglab_root
        self.clean_rawdata_root = clean_rawdata_root
        self.scripts_dir = scripts_dir
        self.timeout_seconds = timeout_seconds
        self.extra_environment = extra_environment or {}

    async def inspect(self, source: Path, destination: Path) -> EegDatasetSummary:
        environment = self._environment(
            {
                "EEG_AGENT_EEG_INPUT": str(source),
                "EEG_AGENT_EEG_OUTPUT": str(destination),
            }
        )
        await self._run(self._batch_command, environment)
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

    async def preprocess(self, source: Path, config_path: Path, staging_dir: Path) -> Path:
        """Run the fixed continuous-preprocessing entrypoint and return its control JSON."""

        result_path = staging_dir / "preprocess_result.json"
        environment = self._environment(
            {
                "EEG_AGENT_EEG_INPUT": str(source),
                "EEG_AGENT_PREPROCESS_CONFIG": str(config_path),
                "EEG_AGENT_PREPROCESS_STAGING": str(staging_dir),
                "EEG_AGENT_PREPROCESS_RESULT": str(result_path),
            }
        )
        await self._run(self._preprocess_batch_command, environment)
        output_is_regular = await asyncio.to_thread(
            lambda: result_path.is_file() and not result_path.is_symlink()
        )
        if not output_is_regular:
            raise RuntimeError("MATLAB completed without producing the preprocessing result JSON")
        return result_path

    async def workbench(
        self,
        action: str,
        config_path: Path,
        staging_dir: Path,
        *,
        timeout_seconds: float | None = None,
    ) -> Path:
        """Run one audited workbench action and return its structured result."""

        result_path = staging_dir / "workbench_result.json"
        environment = self._environment(
            {
                "EEG_AGENT_WORKBENCH_ACTION": action,
                "EEG_AGENT_WORKBENCH_CONFIG": str(config_path),
                "EEG_AGENT_WORKBENCH_STAGING": str(staging_dir),
                "EEG_AGENT_WORKBENCH_RESULT": str(result_path),
            }
        )
        await self._run(
            self._workbench_batch_command,
            environment,
            timeout_seconds=timeout_seconds,
        )
        if not result_path.is_file() or result_path.is_symlink():
            raise RuntimeError(f"MATLAB action {action} did not produce a result JSON")
        return result_path

    def _environment(self, values: dict[str, str]) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(self.extra_environment)
        environment.update(
            {
                "EEG_AGENT_EEGLAB_ROOT": str(self.eeglab_root or ""),
                "EEG_AGENT_CLEANRAWDATA_ROOT": str(self.clean_rawdata_root or ""),
                "EEG_AGENT_MATLAB_SCRIPTS": str(self.scripts_dir),
            }
        )
        environment.update(values)
        return environment

    async def _run(
        self,
        batch_command: str,
        environment: dict[str, str],
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                str(self.executable),
                "-batch",
                batch_command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"MATLAB executable not found: {self.executable}") from exc
        try:
            timeout = timeout_seconds or self.timeout_seconds
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError:
            process.kill()
            await process.communicate()
            raise RuntimeError(f"MATLAB exceeded {timeout:g} seconds") from None
        if process.returncode != 0:
            detail = (stderr or stdout).decode("utf-8", errors="replace")[-4_000:]
            raise RuntimeError(f"MATLAB exited with code {process.returncode}: {detail}")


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
