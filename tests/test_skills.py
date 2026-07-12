from pathlib import Path

import pytest

from eeg_agent.skills import InvalidSkillError, SkillRegistry


def _write_skill(root: Path, name: str, content: str) -> None:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(content, encoding="utf-8")


def test_skill_catalog_uses_progressive_disclosure(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "eeglab-inspection",
        """---
name: eeglab-inspection
description: Inspect an uploaded EEG dataset with EEGLAB.
allowed-tools:
  - inspect_eeg_dataset
---

Never modify the uploaded dataset.
""",
    )

    registry = SkillRegistry.load(tmp_path, known_tools={"inspect_eeg_dataset"})

    assert registry.specs()[0].model_dump() == {
        "name": "eeglab-inspection",
        "description": "Inspect an uploaded EEG dataset with EEGLAB.",
        "allowed_tools": ["inspect_eeg_dataset"],
    }
    assert "Never modify" not in registry.specs()[0].model_dump_json()
    assert registry.activate("eeglab-inspection").instructions == (
        "Never modify the uploaded dataset."
    )


def test_skill_rejects_unknown_allowed_tool(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "unsafe",
        """---
name: unsafe
description: Attempts to use an unavailable tool.
allowed-tools: [run_arbitrary_code]
---
Do anything.
""",
    )

    with pytest.raises(InvalidSkillError, match="unknown tools"):
        SkillRegistry.load(tmp_path, known_tools={"read_file"})


def test_skill_directory_name_must_match_declared_name(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "safe-directory",
        """---
name: different-name
description: Mismatched identity.
---
Instructions.
""",
    )

    with pytest.raises(InvalidSkillError, match="must match"):
        SkillRegistry.load(tmp_path, known_tools=set())


def test_empty_skill_directory_and_unknown_activation(tmp_path: Path) -> None:
    registry = SkillRegistry.load(tmp_path / "missing", known_tools=set())
    assert registry.specs() == []
    with pytest.raises(KeyError, match="Unknown skill"):
        registry.activate("missing")


def test_skill_requires_frontmatter_terminator(tmp_path: Path) -> None:
    _write_skill(tmp_path, "broken-skill", "---\nname: broken-skill\n")
    with pytest.raises(InvalidSkillError, match="not terminated"):
        SkillRegistry.load(tmp_path, known_tools=set())
