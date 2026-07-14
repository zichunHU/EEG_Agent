"""Contracts for audited continuous EEG preprocessing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import ClassVar, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from eeg_agent.domain import Artifact, ObservationStatus, PermissionLevel, ToolSpec
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput
from .matlab import MatlabRunner, clean_rawdata_version_at_least


class ContinuousPreprocessInput(ToolInput):
    """Validated configuration for the only supported preprocessing profile."""

    path: str = Field(min_length=1, max_length=500)
    profile: Literal["continuous-qc-v1"] = "continuous-qc-v1"
    highpass_hz: float = Field(default=1.0, ge=0.5, le=45.0)
    lowpass_hz: float = Field(default=45.0, ge=0.5, le=45.0)
    reference_mode: Literal["average", "keep_existing", "channels"] = "average"
    reference_channels: list[str] = Field(default_factory=list, max_length=32)
    flatline_max_seconds: float = Field(default=5.0, gt=0, le=600.0)
    channel_correlation_min: float = Field(default=0.8, gt=0, le=1.0)
    line_noise_criterion: float = Field(default=4.0, gt=0, le=100.0)

    @model_validator(mode="after")
    def validate_profile(self) -> Self:
        if self.highpass_hz >= self.lowpass_hz:
            raise ValueError("highpass_hz must be lower than lowpass_hz")
        if self.reference_mode == "channels" and not self.reference_channels:
            raise ValueError("reference_channels are required when reference_mode is channels")
        if self.reference_mode != "channels" and self.reference_channels:
            raise ValueError("reference_channels require reference_mode=channels")
        if any(not channel.strip() for channel in self.reference_channels):
            raise ValueError("reference channel labels must not be blank")
        if len(set(self.reference_channels)) != len(self.reference_channels):
            raise ValueError("reference channel labels must be unique")
        return self


class PreprocessOutputManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class MatlabContinuousPreprocessResult(BaseModel):
    """Control result written by the project-owned MATLAB entrypoint."""

    model_config = ConfigDict(extra="forbid")

    source_format: Literal["set", "vhdr"]
    sampling_rate: float = Field(gt=0)
    before_channel_count: int = Field(ge=4)
    after_cleaning_channel_count: int = Field(ge=0)
    removed_channels: list[str]
    interpolated_channels: list[str]
    reference: str
    channel_location_status: Literal["complete"]
    matlab_version: str
    eeglab_version: str
    clean_rawdata_version: str
    output_manifest: list[PreprocessOutputManifestEntry] = Field(default_factory=list)


class PreprocessArtifact(BaseModel):
    path: str
    artifact_type: str
    description: str
    size_bytes: int = Field(ge=0)
    sha256: str


class ContinuousPreprocessOutput(BaseModel):
    profile: Literal["continuous-qc-v1"]
    source_path: str
    sampling_rate: float = Field(gt=0)
    before_channel_count: int = Field(ge=4)
    after_cleaning_channel_count: int = Field(ge=0)
    removed_channels: list[str]
    interpolated_channels: list[str]
    reference: str
    artifacts: list[PreprocessArtifact]


class PreprocessContinuousEegTool:
    """Produce a derived continuous EEG dataset through one audited MATLAB command."""

    input_model: type[BaseModel] = ContinuousPreprocessInput
    output_model: type[BaseModel] = ContinuousPreprocessOutput
    spec = ToolSpec(
        name="preprocess_continuous_eeg",
        description=(
            "Preprocess an uploaded continuous EEGLAB SET or BrainVision dataset with the "
            "fixed project MATLAB entrypoint. Original uploads stay unchanged and all "
            "derived datasets, QC plots, and provenance are immutable run artifacts."
        ),
        input_schema=ContinuousPreprocessInput.model_json_schema(),
        output_schema=ContinuousPreprocessOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIRM,
        always_confirm=True,
        required_successful_tool="inspect_eeg_dataset",
        include_defaults_in_permission=True,
        timeout_seconds=600,
        max_result_size=100_000,
        required_skill="eeglab-continuous-preprocessing",
    )

    _result_name = "preprocess_result.json"
    _config_name = "preprocess_config.json"
    _output_files: ClassVar[dict[str, tuple[str, str]]] = {
        "continuous_preprocessed.set": ("set", "Preprocessed continuous EEGLAB dataset"),
        "continuous_preprocessed.fdt": ("fdt", "Preprocessed continuous EEG binary data"),
        "pre_post_psd.png": ("png", "Preprocessing quality-control PSD comparison"),
        "bad_channels_topography.png": ("png", "Automatic bad-channel quality-control map"),
    }

    def __init__(self, runner: MatlabRunner) -> None:
        self.runner = runner

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = ContinuousPreprocessInput.model_validate(tool_input)
        inspection = await self._require_completed_inspection(context, request.path)
        self._validate_reference_channels(request, inspection)
        source = context.workspace.resolve_relative(context.run_id, request.path)
        self._validate_source(source)
        source_paths = self._source_bundle(source)
        before_hashes = await asyncio.to_thread(self._hash_paths, source_paths)
        staging = context.workspace.staging_path(
            context.run_id, f"continuous-preprocess-{context.step_id}"
        )
        if await asyncio.to_thread(staging.exists):
            raise WorkspaceError(f"Preprocessing staging directory already exists: {staging.name}")
        await asyncio.to_thread(staging.mkdir, parents=True)
        published: list[Path] = []
        try:
            config_path = staging / self._config_name
            resolved_config = request.model_dump(mode="json", exclude={"path"})
            await asyncio.to_thread(
                config_path.write_text,
                json.dumps(resolved_config, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            result_path = await self.runner.preprocess(source, config_path, staging)
            after_hashes = await asyncio.to_thread(self._hash_paths, source_paths)
            if before_hashes != after_hashes:
                raise WorkspaceError(
                    "MATLAB modified an uploaded source file; derived artifacts were discarded"
                )
            result = await self._read_result(result_path)
            self._validate_nyquist(request, result)
            self._validate_result(request, result)
            self._validate_staging(staging, result)
            artifact_specs = await self._publish_outputs(
                context, staging, result, resolved_config, before_hashes, published
            )
            await self._register_artifacts(context, artifact_specs)
            return ContinuousPreprocessOutput(
                profile=request.profile,
                source_path=request.path,
                sampling_rate=result.sampling_rate,
                before_channel_count=result.before_channel_count,
                after_cleaning_channel_count=result.after_cleaning_channel_count,
                removed_channels=result.removed_channels,
                interpolated_channels=result.interpolated_channels,
                reference=result.reference,
                artifacts=artifact_specs,
            )
        except Exception:
            for path in published:
                await asyncio.to_thread(path.unlink, missing_ok=True)
            raise
        finally:
            await asyncio.to_thread(shutil.rmtree, staging, True)

    @staticmethod
    def _validate_source(source: Path) -> None:
        if not source.is_file() or source.is_symlink():
            raise WorkspaceError("EEG dataset does not exist or is not a regular file")
        if source.suffix.lower() not in {".set", ".vhdr"}:
            raise WorkspaceError("Only EEGLAB .set and BrainVision .vhdr inputs are supported")

    @staticmethod
    async def _require_completed_inspection(context: ToolContext, path: str) -> dict[str, object]:
        """Return the prior successful inspection for this exact uploaded source."""

        steps = await context.repository.list_steps(context.run_id)
        for step in reversed(steps):
            if (
                step.plan.tool_name == "inspect_eeg_dataset"
                and step.plan.tool_input.get("path") == path
                and step.observation is not None
                and step.observation.status is ObservationStatus.SUCCESS
                and isinstance(step.observation.content, dict)
            ):
                return step.observation.content
        raise WorkspaceError(
            "Preprocessing requires a successful inspect_eeg_dataset observation for this dataset"
        )

    @staticmethod
    def _validate_reference_channels(
        request: ContinuousPreprocessInput, inspection: dict[str, object]
    ) -> None:
        if request.reference_mode != "channels":
            return
        known_channels = inspection.get("channel_names")
        if not isinstance(known_channels, list) or not all(
            isinstance(channel, str) for channel in known_channels
        ):
            raise WorkspaceError("Dataset inspection did not provide usable channel labels")
        missing = sorted(set(request.reference_channels) - set(known_channels))
        if missing:
            raise WorkspaceError(
                "Requested reference channels are not in the inspected dataset: "
                + ", ".join(missing)
            )

    @staticmethod
    def _source_bundle(source: Path) -> list[Path]:
        bundle = [source]
        if source.suffix.lower() == ".set":
            companion = source.with_suffix(".fdt")
            if not companion.is_file() or companion.is_symlink():
                raise WorkspaceError("EEGLAB FDT companion is missing or not a regular file")
            bundle.append(companion)
            return bundle

        header = source.read_text(encoding="utf-8-sig", errors="replace")
        names = []
        for key in ("DataFile", "MarkerFile"):
            match = re.search(rf"^{key}\s*=\s*(.+?)\s*$", header, flags=re.MULTILINE)
            if match:
                names.append(match.group(1))
        if len(names) != 2:
            raise WorkspaceError("BrainVision header must declare DataFile and MarkerFile")
        root = source.parent.resolve()
        for name in names:
            candidate = (source.parent / name).resolve()
            if (
                not candidate.is_relative_to(root)
                or not candidate.is_file()
                or candidate.is_symlink()
            ):
                raise WorkspaceError(f"BrainVision companion file is missing or unsafe: {name}")
            bundle.append(candidate)
        return bundle

    @staticmethod
    def _hash_paths(paths: list[Path]) -> dict[str, str]:
        return {str(path): PreprocessContinuousEegTool._hash_file(path)[1] for path in paths}

    @staticmethod
    def _hash_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()

    @staticmethod
    async def _read_result(path: Path) -> MatlabContinuousPreprocessResult:
        try:
            content = await asyncio.to_thread(path.read_text, encoding="utf-8")
            return MatlabContinuousPreprocessResult.model_validate_json(content)
        except (OSError, ValidationError, ValueError) as exc:
            raise RuntimeError(f"MATLAB produced an invalid preprocessing result: {exc}") from exc

    @staticmethod
    def _validate_nyquist(
        request: ContinuousPreprocessInput, result: MatlabContinuousPreprocessResult
    ) -> None:
        if request.lowpass_hz >= result.sampling_rate / 2:
            raise WorkspaceError("lowpass_hz must be below the dataset Nyquist frequency")

    @staticmethod
    def _validate_result(
        request: ContinuousPreprocessInput, result: MatlabContinuousPreprocessResult
    ) -> None:
        if result.after_cleaning_channel_count < 4:
            raise WorkspaceError(
                "Fewer than four channels remained after automatic quality control"
            )
        if result.channel_location_status != "complete":
            raise WorkspaceError("Preprocessing requires complete valid channel locations")
        if not clean_rawdata_version_at_least(result.clean_rawdata_version):
            raise WorkspaceError("Clean Rawdata 2.91 or later is required")
        if request.reference_mode == "channels" and (
            set(request.reference_channels) & set(result.removed_channels)
        ):
            raise WorkspaceError(
                "A requested reference channel was rejected by automatic quality control"
            )

    def _validate_staging(self, staging: Path, result: MatlabContinuousPreprocessResult) -> None:
        expected = {*self._output_files, self._config_name, self._result_name}
        actual = {path.name for path in staging.iterdir()}
        if actual != expected:
            raise RuntimeError("MATLAB preprocessing produced unexpected staging files")
        manifest = {entry.name: entry for entry in result.output_manifest}
        if set(manifest) != set(self._output_files) or len(manifest) != len(result.output_manifest):
            raise RuntimeError("MATLAB preprocessing result has an invalid output manifest")
        for name in expected:
            path = staging / name
            if not path.is_file() or path.is_symlink():
                raise RuntimeError(f"MATLAB preprocessing output is missing or unsafe: {name}")
        for name, entry in manifest.items():
            size, sha256 = self._hash_file(staging / name)
            if size != entry.size_bytes or sha256 != entry.sha256:
                raise RuntimeError(f"MATLAB preprocessing output manifest mismatch: {name}")

    async def _publish_outputs(
        self,
        context: ToolContext,
        staging: Path,
        result: MatlabContinuousPreprocessResult,
        resolved_config: dict[str, object],
        source_hashes: dict[str, str],
        published: list[Path],
    ) -> list[PreprocessArtifact]:
        prefix = f"{context.step_id}_continuous"
        binary_names = {
            "continuous_preprocessed.set": f"{prefix}_preprocessed.set",
            "continuous_preprocessed.fdt": f"{prefix}_preprocessed.fdt",
            "pre_post_psd.png": f"{prefix}_pre_post_psd.png",
            "bad_channels_topography.png": f"{prefix}_bad_channels_topography.png",
        }
        all_target_names = [
            *binary_names.values(),
            f"{prefix}_preprocessing.json",
            f"{prefix}_preprocessing.md",
        ]
        targets = [
            context.workspace.artifact_path(context.run_id, target_name)
            for target_name in all_target_names
        ]
        for target in targets:
            if await asyncio.to_thread(target.exists):
                raise WorkspaceError("A preprocessing artifact path already exists for this step")
        artifacts: list[PreprocessArtifact] = []
        for source_name, target_name in binary_names.items():
            target = context.workspace.artifact_path(context.run_id, target_name)
            await asyncio.to_thread(self._link_without_overwrite, staging / source_name, target)
            published.append(target)
            artifact_type, description = self._output_files[source_name]
            artifacts.append(await self._artifact_from_path(target, artifact_type, description))

        provenance_name = f"{prefix}_preprocessing.json"
        provenance_path = context.workspace.artifact_path(context.run_id, provenance_name)
        provenance = {
            "profile": "continuous-qc-v1",
            "source_hashes": source_hashes,
            "resolved_config": resolved_config,
            "matlab_result": result.model_dump(mode="json"),
            "derived_artifacts": [artifact.model_dump(mode="json") for artifact in artifacts],
            "limitations": [
                (
                    "No ASR, time-window rejection, ICA, epoching, ERP, or time-frequency "
                    "analysis ran."
                ),
                (
                    "Automatic bad-channel processing is a quality-control operation, not a "
                    "scientific conclusion."
                ),
            ],
        }
        await self._write_new_text(
            provenance_path, json.dumps(provenance, ensure_ascii=False, indent=2)
        )
        published.append(provenance_path)
        artifacts.append(
            await self._artifact_from_path(
                provenance_path,
                "json",
                "Continuous preprocessing provenance",
            )
        )

        report_name = f"{prefix}_preprocessing.md"
        report_path = context.workspace.artifact_path(context.run_id, report_name)
        report = self._render_report(result, resolved_config, artifacts)
        await self._write_new_text(report_path, report)
        published.append(report_path)
        artifacts.append(
            await self._artifact_from_path(
                report_path,
                "md",
                "Continuous preprocessing quality-control summary",
            )
        )
        return artifacts

    @staticmethod
    async def _write_new_text(path: Path, content: str) -> None:
        if await asyncio.to_thread(path.exists):
            raise WorkspaceError(f"Artifact already exists: {path.name}")
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            await asyncio.to_thread(temporary.write_text, content, encoding="utf-8")
            await asyncio.to_thread(os.link, temporary, path)
        finally:
            await asyncio.to_thread(temporary.unlink, missing_ok=True)

    @staticmethod
    async def _artifact_from_path(
        path: Path, artifact_type: str, description: str
    ) -> PreprocessArtifact:
        size, sha256 = await asyncio.to_thread(PreprocessContinuousEegTool._hash_file, path)
        return PreprocessArtifact(
            path=f"artifacts/{path.name}",
            artifact_type=artifact_type,
            description=description,
            size_bytes=size,
            sha256=sha256,
        )

    @staticmethod
    def _link_without_overwrite(source: Path, target: Path) -> None:
        """Publish on the same filesystem without replacing a pre-existing Artifact."""

        os.link(source, target)
        source.unlink()

    @staticmethod
    async def _register_artifacts(
        context: ToolContext, artifacts: list[PreprocessArtifact]
    ) -> None:
        await context.repository.add_artifacts(
            [
                Artifact(
                    artifact_id=f"artifact_{uuid4().hex}",
                    run_id=context.run_id,
                    artifact_type=artifact.artifact_type,
                    relative_path=artifact.path,
                    created_by_step=context.step_id,
                    description=artifact.description,
                    size_bytes=artifact.size_bytes,
                    sha256=artifact.sha256,
                    created_at=utc_now(),
                )
                for artifact in artifacts
            ]
        )

    @staticmethod
    def _render_report(
        result: MatlabContinuousPreprocessResult,
        config: dict[str, object],
        artifacts: list[PreprocessArtifact],
    ) -> str:
        lines = [
            "# 连续 EEG 预处理质量控制摘要",
            "",
            "## 已执行的受控处理",
            "",
            "- Profile: `continuous-qc-v1`",
            f"- 采样率: {result.sampling_rate:g} Hz",
            f"- 通道数: {result.before_channel_count} → "
            f"{result.after_cleaning_channel_count}（自动质控后）",
            f"- 自动处理并插值的通道: {', '.join(result.interpolated_channels) or '无'}",
            f"- 重参考: {result.reference}",
            "",
            "## 最终配置",
            "",
            "```json",
            json.dumps(config, ensure_ascii=False, indent=2),
            "```",
            "",
            "## 限制",
            "",
            "- 未执行 ASR、时间窗剔除、ICA、分段、ERP 或时频分析。",
            "- 坏通道自动处理与 QC 图仅描述处理观察，不能单独支持脑区或统计结论。",
            "",
            "## 产物",
            "",
        ]
        lines.extend(f"- `{artifact.path}` — {artifact.description}" for artifact in artifacts)
        return "\n".join(lines) + "\n"
