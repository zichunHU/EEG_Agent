"""Run-scoped filesystem boundary and upload policy."""

from __future__ import annotations

import re
from pathlib import Path, PurePath

ALLOWED_UPLOAD_EXTENSIONS = {
    ".bdf",
    ".cnt",
    ".csv",
    ".docx",
    ".edf",
    ".eeg",
    ".fdt",
    ".fif",
    ".jpeg",
    ".jpg",
    ".json",
    ".mat",
    ".md",
    ".pdf",
    ".png",
    ".set",
    ".tsv",
    ".txt",
    ".vhdr",
    ".vmrk",
    ".xls",
    ".xlsx",
}

READABLE_TEXT_EXTENSIONS = {".csv", ".json", ".md", ".tsv", ".txt", ".vhdr", ".vmrk"}
WRITABLE_ARTIFACT_EXTENSIONS = {
    ".csv",
    ".fdt",
    ".jpeg",
    ".jpg",
    ".json",
    ".mat",
    ".md",
    ".png",
    ".set",
    ".txt",
}


class WorkspaceError(ValueError):
    pass


class WorkspaceManager:
    """Construct and validate paths confined to a run workspace."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir.resolve()

    def ensure_run(self, run_id: str) -> Path:
        run_dir = self.run_dir(run_id)
        (run_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (run_dir / "staging").mkdir(parents=True, exist_ok=True)
        return run_dir

    def run_dir(self, run_id: str) -> Path:
        if not run_id.startswith("run_") or not run_id[4:].isalnum():
            raise WorkspaceError("Invalid run id")
        candidate = (self.runs_dir / run_id).resolve()
        if not candidate.is_relative_to(self.runs_dir):
            raise WorkspaceError("Run path escapes workspace root")
        return candidate

    @staticmethod
    def validate_filename(filename: str, *, allowed_extensions: set[str]) -> str:
        if not filename or filename in {".", ".."}:
            raise WorkspaceError("Filename is required")
        if PurePath(filename).name != filename or "/" in filename or "\\" in filename:
            raise WorkspaceError("Filename must not contain a path")
        if Path(filename).suffix.lower() not in allowed_extensions:
            raise WorkspaceError(f"File extension is not allowed: {Path(filename).suffix}")
        return filename

    def upload_path(self, run_id: str, filename: str) -> Path:
        safe_name = self.validate_filename(filename, allowed_extensions=ALLOWED_UPLOAD_EXTENSIONS)
        run_dir = self.ensure_run(run_id)
        return self._confined(run_dir, Path("uploads") / safe_name)

    def artifact_path(self, run_id: str, filename: str) -> Path:
        safe_name = self.validate_filename(
            filename, allowed_extensions=WRITABLE_ARTIFACT_EXTENSIONS
        )
        run_dir = self.ensure_run(run_id)
        return self._confined(run_dir, Path("artifacts") / safe_name)

    def staging_path(self, run_id: str, name: str) -> Path:
        """Return a project-owned, run-confined temporary working directory."""

        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", name):
            raise WorkspaceError("Invalid staging directory name")
        run_dir = self.ensure_run(run_id)
        return self._confined(run_dir, Path("staging") / name)

    def resolve_relative(self, run_id: str, relative_path: str) -> Path:
        run_dir = self.ensure_run(run_id)
        return self._confined(run_dir, Path(relative_path))

    @staticmethod
    def _confined(run_dir: Path, relative_path: Path) -> Path:
        if relative_path.is_absolute():
            raise WorkspaceError("Absolute paths are not allowed")
        candidate = (run_dir / relative_path).resolve()
        if not candidate.is_relative_to(run_dir.resolve()):
            raise WorkspaceError("Path escapes run workspace")
        return candidate
