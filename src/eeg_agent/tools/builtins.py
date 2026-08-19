"""Minimal production-safe tools included with harness v0.1.0."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from eeg_agent.domain import Artifact, PermissionLevel, ToolSpec
from eeg_agent.domain.models import utc_now
from eeg_agent.workspace import READABLE_TEXT_EXTENSIONS, WorkspaceError

from .base import HarnessTool, ToolContext


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmptyInput(ToolInput):
    pass


class WorkspaceFileView(BaseModel):
    name: str
    path: str
    size_bytes: int
    kind: str


class ListWorkspaceOutput(BaseModel):
    files: list[WorkspaceFileView]
    artifacts: list[WorkspaceFileView]


class ListWorkspaceTool:
    input_model: type[BaseModel] = EmptyInput
    output_model: type[BaseModel] = ListWorkspaceOutput
    spec = ToolSpec(
        name="list_workspace",
        description="List uploaded files and generated artifacts for the current run.",
        input_schema=EmptyInput.model_json_schema(),
        output_schema=ListWorkspaceOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        del tool_input
        files = await context.repository.list_uploaded_files(context.run_id)
        artifacts = await context.repository.list_artifacts(context.run_id)
        return ListWorkspaceOutput(
            files=[
                WorkspaceFileView(
                    name=item.original_name,
                    path=item.relative_path,
                    size_bytes=item.size_bytes,
                    kind="upload",
                )
                for item in files
            ],
            artifacts=[
                WorkspaceFileView(
                    name=Path(item.relative_path).name,
                    path=item.relative_path,
                    size_bytes=item.size_bytes,
                    kind=item.artifact_type,
                )
                for item in artifacts
            ],
        )


class ReadFileInput(ToolInput):
    path: str = Field(min_length=1, max_length=500)


class ReadFileOutput(BaseModel):
    path: str
    content: str
    truncated: bool
    size_bytes: int


class ReadFileTool:
    input_model: type[BaseModel] = ReadFileInput
    output_model: type[BaseModel] = ReadFileOutput
    spec = ToolSpec(
        name="read_file",
        description="Read a UTF-8 text file confined to the current run workspace.",
        input_schema=ReadFileInput.model_json_schema(),
        output_schema=ReadFileOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
    )
    _read_limit = 65_536

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = ReadFileInput.model_validate(tool_input)
        path = context.workspace.resolve_relative(context.run_id, request.path)
        if path.suffix.lower() not in READABLE_TEXT_EXTENSIONS:
            raise WorkspaceError(f"File is not a supported text format: {path.suffix}")
        if not path.is_file() or path.is_symlink():
            raise WorkspaceError("File does not exist or is not a regular file")
        size = path.stat().st_size
        data = await asyncio.to_thread(self._read_limited, path)
        return ReadFileOutput(
            path=request.path,
            content=data.decode("utf-8"),
            truncated=size > self._read_limit,
            size_bytes=size,
        )

    @classmethod
    def _read_limited(cls, path: Path) -> bytes:
        with path.open("rb") as handle:
            return handle.read(cls._read_limit)


class WriteArtifactInput(ToolInput):
    name: str = Field(min_length=1, max_length=200)
    content: str = Field(max_length=1_000_000)
    description: str = Field(default="Generated text artifact", max_length=1_000)


class WriteArtifactOutput(BaseModel):
    artifact_id: str
    path: str
    size_bytes: int
    sha256: str


class WriteArtifactTool:
    input_model: type[BaseModel] = WriteArtifactInput
    output_model: type[BaseModel] = WriteArtifactOutput
    spec = ToolSpec(
        name="write_artifact",
        description="Write a Markdown, JSON, or text artifact inside the current run workspace.",
        input_schema=WriteArtifactInput.model_json_schema(),
        output_schema=WriteArtifactOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIGURABLE,
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = WriteArtifactInput.model_validate(tool_input)
        name = request.name
        path = context.workspace.artifact_path(context.run_id, name)
        # Bundle JSON files are often retried after a validation failure.  Keep
        # the immutable failed attempt and publish a run-local revision instead
        # of overwriting it; ordinary user artifacts retain the strict duplicate
        # error so accidental overwrites remain impossible.
        if path.exists() and name in {
            "report_bindings.json",
            "manifest.json",
            "provenance.json",
            "dataset_versions.json",
        }:
            suffix = context.step_id.removeprefix("step_")[:8]
            name = f"{path.stem}_{suffix}{path.suffix}"
            counter = 2
            while context.workspace.artifact_path(context.run_id, name).exists():
                name = f"{path.stem}_{suffix}_{counter}{path.suffix}"
                counter += 1
            path = context.workspace.artifact_path(context.run_id, name)
        elif path.exists():
            raise WorkspaceError(f"Artifact already exists: {request.name}")
        payload = request.content.encode("utf-8")
        if len(payload) > 1_000_000:
            raise WorkspaceError("Artifact exceeds the 1 MB text limit")
        temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            await asyncio.to_thread(temp_path.write_bytes, payload)
            await asyncio.to_thread(temp_path.replace, path)
            digest = hashlib.sha256(payload).hexdigest()
            artifact = Artifact(
                artifact_id=f"artifact_{uuid4().hex}",
                run_id=context.run_id,
                artifact_type=path.suffix.lstrip("."),
                relative_path=f"artifacts/{path.name}",
                created_by_step=context.step_id,
                description=request.description,
                size_bytes=len(payload),
                sha256=digest,
                created_at=utc_now(),
            )
            await context.repository.add_artifact(artifact)
        except Exception:
            path.unlink(missing_ok=True)
            temp_path.unlink(missing_ok=True)
            raise
        return WriteArtifactOutput(
            artifact_id=artifact.artifact_id,
            path=artifact.relative_path,
            size_bytes=artifact.size_bytes,
            sha256=artifact.sha256,
        )


class MarkdownReportInput(ToolInput):
    name: str = Field(default="report.md", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.md$")
    content: str = Field(min_length=1, max_length=1_000_000)
    description: str = Field(default="Evidence-bounded EEG analysis report", max_length=1_000)


class WriteMarkdownReportTool:
    input_model: type[BaseModel] = MarkdownReportInput
    output_model: type[BaseModel] = WriteArtifactOutput
    spec = ToolSpec(
        name="write_markdown_report",
        description="Write a Markdown analysis report as a run artifact without overwriting files.",
        input_schema=MarkdownReportInput.model_json_schema(),
        output_schema=WriteArtifactOutput.model_json_schema(),
        permission_level=PermissionLevel.CONFIGURABLE,
        required_skill="markdown-report-authoring",
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = MarkdownReportInput.model_validate(tool_input)
        return await WriteArtifactTool().execute(
            WriteArtifactInput(**request.model_dump()),
            context,
        )


def build_builtin_tools() -> list[HarnessTool]:
    return [ListWorkspaceTool(), ReadFileTool(), WriteArtifactTool(), WriteMarkdownReportTool()]
