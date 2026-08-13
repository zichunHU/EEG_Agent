"""Reproducibility snapshot generation for final scientific bundles."""

from __future__ import annotations

import asyncio
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from eeg_agent.canonical import canonical_hash
from eeg_agent.domain import DatasetVersion, EventType
from eeg_agent.models.openai_compatible import prompt_set_hash
from eeg_agent.paradigms import ParadigmConfig
from eeg_agent.storage import Repository

PROJECT_ROOT = Path(__file__).resolve().parents[2]


async def build_provenance(
    *,
    repository: Repository,
    run_id: str,
    paradigm: ParadigmConfig,
    versions: list[DatasetVersion],
) -> dict[str, Any]:
    git_commit, packages, skill_hash = await asyncio.gather(
        asyncio.to_thread(_git_commit),
        asyncio.to_thread(_python_packages),
        asyncio.to_thread(_skill_hash),
    )
    model_events = [
        event.payload
        for event in await repository.list_events(run_id, limit=10_000)
        if event.event_type is EventType.MODEL_INVOKED
    ]
    model_event = model_events[-1] if model_events else None
    model_profile = model_event.get("profile_snapshot") if model_event else None
    matlab_version = _latest_metadata_value(versions, "matlab_version")
    eeglab_version = _latest_metadata_value(versions, "eeglab_version")
    analysis_protocol = {
        "erp": paradigm.erp.model_dump(mode="json"),
        "tfr": paradigm.tfr.model_dump(mode="json"),
    }
    return {
        "git_commit": git_commit,
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "python_packages": packages,
        "matlab_version": matlab_version,
        "eeglab_version": eeglab_version,
        "paradigm_version": {
            "paradigm_id": paradigm.paradigm_id,
            "config_hash": paradigm.config_hash,
        },
        "analysis_protocol": analysis_protocol,
        "analysis_protocol_hash": canonical_hash(analysis_protocol),
        "model_profile_revision": {
            "profile": model_profile,
            "revision_hash": model_event.get("profile_revision") if model_event else None,
        },
        "prompt_hash": prompt_set_hash(),
        "skill_hash": skill_hash,
    }


def _git_commit() -> str | None:
    executable = shutil.which("git")
    if executable is None:
        return None
    completed = subprocess.run(  # noqa: S603 - executable is resolved locally by shutil.which
        [executable, "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _python_packages() -> dict[str, str]:
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[name] = distribution.version
    return dict(sorted(packages.items(), key=lambda item: item[0].casefold()))


def _skill_hash() -> str:
    rows = []
    for path in sorted((PROJECT_ROOT / "skills").glob("*/SKILL.md")):
        rows.append(
            {
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "content": path.read_text(encoding="utf-8"),
            }
        )
    return canonical_hash(rows)


def _latest_metadata_value(versions: list[DatasetVersion], key: str) -> Any:
    for version in reversed(versions):
        if value := version.metadata.get(key):
            return value
    return None
