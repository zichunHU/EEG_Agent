"""Immutable source-bundle resolution for audited EEG processing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from eeg_agent.workspace import WorkspaceError, WorkspaceManager


@dataclass(frozen=True, slots=True)
class DatasetMember:
    path: Path
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class EegDatasetBundle:
    run_id: str
    primary_path: Path
    members: list[DatasetMember]

    @classmethod
    def resolve(
        cls,
        workspace: WorkspaceManager,
        run_id: str,
        relative_path: str,
    ) -> EegDatasetBundle:
        primary = workspace.resolve_relative(run_id, relative_path)
        if not primary.is_file() or primary.is_symlink():
            raise WorkspaceError("EEG dataset is missing or unsafe")
        suffix = primary.suffix.lower()
        if suffix not in {".set", ".vhdr"}:
            raise WorkspaceError("Full processing supports only EEGLAB SET and BrainVision VHDR")

        paths = [primary]
        if suffix == ".set":
            companion = primary.with_suffix(".fdt")
            if companion.exists():
                paths.append(companion)
        else:
            text = primary.read_text(encoding="utf-8-sig", errors="replace")
            names: list[str] = []
            for key in ("DataFile", "MarkerFile"):
                match = re.search(rf"^{key}\s*=\s*(.+?)\s*$", text, flags=re.MULTILINE)
                if match is None:
                    raise WorkspaceError(f"BrainVision header is missing {key}")
                names.append(match.group(1))
            if len(set(names)) != len(names):
                raise WorkspaceError("BrainVision header declares a duplicate companion")
            root = primary.parent.resolve()
            for name in names:
                candidate = (primary.parent / name).resolve()
                if (
                    not candidate.is_relative_to(root)
                    or not candidate.is_file()
                    or candidate.is_symlink()
                ):
                    state = (
                        "unsafe"
                        if not candidate.is_relative_to(root) or candidate.is_symlink()
                        else "missing"
                    )
                    raise WorkspaceError(f"BrainVision companion is {state}: {name}")
                paths.append(candidate)

        members = [cls._member(path) for path in paths]
        return cls(run_id=run_id, primary_path=primary, members=members)

    def verify_unchanged(self) -> None:
        for member in self.members:
            current = self._member(member.path)
            if current.size_bytes != member.size_bytes or current.sha256 != member.sha256:
                raise WorkspaceError(
                    f"EEG dataset member changed during processing: {member.path.name}"
                )

    @property
    def source_hashes(self) -> dict[str, str]:
        return {member.path.name: member.sha256 for member in self.members}

    @staticmethod
    def _member(path: Path) -> DatasetMember:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return DatasetMember(path=path, size_bytes=size, sha256=digest.hexdigest())
