from __future__ import annotations

from pathlib import Path

import pytest

from eeg_agent.artifacts import ArtifactPublication, ArtifactPublisher
from eeg_agent.canonical import canonical_json
from eeg_agent.datasets import EegDatasetBundle
from eeg_agent.domain import EvidenceMode, ReportFormat, RunGoal
from eeg_agent.provenance import _git_commit
from eeg_agent.runtime import RunAcceptance
from eeg_agent.storage import Repository
from eeg_agent.workspace import WorkspaceError, WorkspaceManager


def test_canonical_json_accepts_pydantic_models() -> None:
    assert canonical_json(RunGoal(goal="canonical")) == canonical_json(
        RunGoal(goal="canonical").model_dump(mode="json")
    )


def test_provenance_handles_missing_git_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("eeg_agent.provenance.shutil.which", lambda _name: None)

    assert _git_commit() is None


@pytest.fixture
async def foundation(tmp_path: Path) -> tuple[Repository, WorkspaceManager, str]:
    repository = Repository(tmp_path / "state.db")
    await repository.initialize()
    run = await repository.create_run(
        RunGoal(goal="foundation"), max_turns=10, auto_allow_tools=set()
    )
    workspace = WorkspaceManager(tmp_path / "runs")
    workspace.ensure_run(run.run_id)
    return repository, workspace, run.run_id


def test_run_constraints_have_v01_compatible_defaults() -> None:
    goal = RunGoal(goal="legacy", constraints={})

    assert goal.constraints.language == "zh-CN"
    assert goal.constraints.report_format is ReportFormat.MARKDOWN
    assert goal.constraints.evidence_mode is EvidenceMode.AUTO
    assert goal.constraints.avoid_overclaiming is True


@pytest.mark.asyncio
async def test_artifact_publisher_publishes_bundle_with_events_and_hashes(
    foundation: tuple[Repository, WorkspaceManager, str],
) -> None:
    repository, workspace, run_id = foundation
    source_dir = workspace.staging_path(run_id, "publisher-input")
    source_dir.mkdir()
    first = source_dir / "one.json"
    second = source_dir / "two.md"
    first.write_text('{"ok":true}', encoding="utf-8")
    second.write_text("# Result\n", encoding="utf-8")

    artifacts = await ArtifactPublisher(repository, workspace).publish(
        run_id=run_id,
        step_id="step_publish",
        entries=[
            ArtifactPublication(first, "one.json", "json", "machine result"),
            ArtifactPublication(second, "two.md", "md", "human result"),
        ],
    )

    assert [item.relative_path for item in artifacts] == [
        "artifacts/one.json",
        "artifacts/two.md",
    ]
    assert all(len(item.sha256) == 64 for item in artifacts)
    events = await repository.list_events(run_id)
    assert [event.event_type.value for event in events].count("artifact.created") == 2

    with pytest.raises(WorkspaceError, match="already exists"):
        await ArtifactPublisher(repository, workspace).publish(
            run_id=run_id,
            step_id="step_again",
            entries=[ArtifactPublication(first, "one.json", "json", "duplicate")],
        )


@pytest.mark.asyncio
async def test_artifact_publisher_rolls_back_files_when_database_registration_fails(
    foundation: tuple[Repository, WorkspaceManager, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, workspace, run_id = foundation
    source = workspace.staging_path(run_id, "publisher-failure") / "result.json"
    source.parent.mkdir()
    source.write_text("{}", encoding="utf-8")

    async def fail_registration(_artifacts: object) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(repository, "add_artifacts", fail_registration)
    with pytest.raises(RuntimeError, match="database unavailable"):
        await ArtifactPublisher(repository, workspace).publish(
            run_id=run_id,
            step_id="step_failure",
            entries=[ArtifactPublication(source, "result.json", "json", "result")],
        )

    assert not workspace.artifact_path(run_id, "result.json").exists()


@pytest.mark.asyncio
async def test_artifact_publisher_rejects_invalid_or_changed_sources(
    foundation: tuple[Repository, WorkspaceManager, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, workspace, run_id = foundation
    publisher = ArtifactPublisher(repository, workspace)
    source = workspace.staging_path(run_id, "publisher-invalid") / "result.json"
    source.parent.mkdir()
    source.write_text("{}", encoding="utf-8")
    entry = ArtifactPublication(source, "result.json", "json", "result")

    with pytest.raises(WorkspaceError, match="At least one"):
        await publisher.publish(run_id=run_id, step_id=None, entries=[])
    with pytest.raises(WorkspaceError, match="names must be unique"):
        await publisher.publish(run_id=run_id, step_id=None, entries=[entry, entry])
    with pytest.raises(WorkspaceError, match="missing or unsafe"):
        await publisher.publish(
            run_id=run_id,
            step_id=None,
            entries=[
                ArtifactPublication(
                    source.parent / "missing.json",
                    "missing.json",
                    "json",
                    "missing",
                )
            ],
        )

    monkeypatch.setattr(publisher, "_hash_file", lambda _path: (99, "changed"))
    with pytest.raises(WorkspaceError, match="changed while publishing"):
        await publisher.publish(run_id=run_id, step_id=None, entries=[entry])
    assert not workspace.artifact_path(run_id, "result.json").exists()


def test_artifact_copy_rejects_zero_progress_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.bin"
    target = tmp_path / "target.bin"
    source.write_bytes(b"payload")
    monkeypatch.setattr("eeg_agent.artifacts.os.write", lambda _descriptor, _view: 0)

    with pytest.raises(OSError, match="made no progress"):
        ArtifactPublisher._copy_exclusive(source, target)


def test_eeg_dataset_bundle_resolves_brainvision_and_detects_changes(
    foundation: tuple[Repository, WorkspaceManager, str],
) -> None:
    _, workspace, run_id = foundation
    header = workspace.upload_path(run_id, "sample.vhdr")
    data = workspace.upload_path(run_id, "sample.eeg")
    marker = workspace.upload_path(run_id, "sample.vmrk")
    header.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "DataFile=sample.eeg\nMarkerFile=sample.vmrk\n",
        encoding="utf-8",
    )
    data.write_bytes(b"eeg")
    marker.write_text("markers", encoding="utf-8")

    bundle = EegDatasetBundle.resolve(workspace, run_id, "uploads/sample.vhdr")

    assert [member.path.name for member in bundle.members] == [
        "sample.vhdr",
        "sample.eeg",
        "sample.vmrk",
    ]
    bundle.verify_unchanged()
    data.write_bytes(b"changed")
    with pytest.raises(WorkspaceError, match="changed during processing"):
        bundle.verify_unchanged()


@pytest.mark.parametrize(
    ("data_file", "marker_file", "message"),
    [
        ("../escape.eeg", "sample.vmrk", "unsafe"),
        ("sample.eeg", "sample.eeg", "duplicate"),
        ("missing.eeg", "sample.vmrk", "missing"),
    ],
)
def test_eeg_dataset_bundle_rejects_invalid_brainvision_companions(
    foundation: tuple[Repository, WorkspaceManager, str],
    data_file: str,
    marker_file: str,
    message: str,
) -> None:
    _, workspace, run_id = foundation
    header = workspace.upload_path(run_id, "sample.vhdr")
    workspace.upload_path(run_id, "sample.eeg").write_bytes(b"eeg")
    workspace.upload_path(run_id, "sample.vmrk").write_text("markers", encoding="utf-8")
    header.write_text(f"DataFile={data_file}\nMarkerFile={marker_file}\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match=message):
        EegDatasetBundle.resolve(workspace, run_id, "uploads/sample.vhdr")


def test_eeg_dataset_bundle_rejects_symlink(
    foundation: tuple[Repository, WorkspaceManager, str], tmp_path: Path
) -> None:
    _, workspace, run_id = foundation
    target = tmp_path / "outside.eeg"
    target.write_bytes(b"outside")
    header = workspace.upload_path(run_id, "sample.vhdr")
    data = workspace.run_dir(run_id) / "uploads" / "sample.eeg"
    try:
        data.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symbolic-link privilege is unavailable: {exc}")
    workspace.upload_path(run_id, "sample.vmrk").write_text("markers", encoding="utf-8")
    header.write_text("DataFile=sample.eeg\nMarkerFile=sample.vmrk\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="unsafe"):
        EegDatasetBundle.resolve(workspace, run_id, "uploads/sample.vhdr")


@pytest.mark.asyncio
async def test_run_acceptance_requires_evidence_bindings_and_requested_pdf(
    foundation: tuple[Repository, WorkspaceManager, str],
) -> None:
    repository, workspace, run_id = foundation
    run = await repository.get_run(run_id)
    run = run.model_copy(
        update={
            "goal": RunGoal(
                goal="grounded",
                constraints={
                    "evidence_mode": "required",
                    "report_format": "pdf",
                },
            )
        }
    )

    result = await RunAcceptance(repository, workspace).evaluate(run)

    assert result.accepted is False
    assert "A Markdown report artifact is required" in result.gaps
    assert "An Evidence Artifact is required when evidence is required" in result.gaps
    assert "report_bindings.json is required when evidence is used" in result.gaps
    assert "A PDF report artifact is required" in result.gaps
