"""Load trusted project skills without consulting user or global skill directories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from eeg_agent.domain import ActiveSkill, SkillSpec


class InvalidSkillError(ValueError):
    """Raised when a project-local skill violates the skill contract."""


class SkillRegistry:
    def __init__(self, skills: dict[str, ActiveSkill]) -> None:
        self._skills = skills

    @classmethod
    def load(
        cls,
        root: Path,
        *,
        known_tools: set[str],
        optional_missing_tool_skills: set[str] | None = None,
    ) -> SkillRegistry:
        if not root.exists():
            return cls({})
        if not root.is_dir() or root.is_symlink():
            raise InvalidSkillError(f"Skills path must be a regular directory: {root}")

        loaded: dict[str, ActiveSkill] = {}
        optional_missing_tool_skills = optional_missing_tool_skills or set()
        for skill_file in sorted(root.glob("*/SKILL.md")):
            if skill_file.is_symlink() or skill_file.parent.is_symlink():
                raise InvalidSkillError(f"Skill symlinks are not allowed: {skill_file}")
            active = cls._parse(skill_file)
            if skill_file.parent.name != active.name:
                raise InvalidSkillError(
                    f"Skill name {active.name!r} must match directory {skill_file.parent.name!r}"
                )
            unknown = sorted(set(active.allowed_tools) - known_tools)
            if unknown:
                # RAG skills remain discoverable even without a configured backend.
                # Activation/execution decides whether retrieval is available; loading
                # the skill preserves the stable skill catalogue contract.
                if active.name in optional_missing_tool_skills:
                    loaded[active.name] = active
                    continue
                raise InvalidSkillError(
                    f"Skill {active.name!r} references unknown tools: {unknown}"
                )
            if active.name in loaded:
                raise InvalidSkillError(f"Duplicate skill: {active.name}")
            loaded[active.name] = active
        return cls(loaded)

    @staticmethod
    def _parse(path: Path) -> ActiveSkill:
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            raise InvalidSkillError(f"Skill is missing YAML frontmatter: {path}")
        try:
            frontmatter_text, instructions = text[4:].split("\n---\n", maxsplit=1)
        except ValueError as exc:
            raise InvalidSkillError(f"Skill frontmatter is not terminated: {path}") from exc
        try:
            raw: Any = yaml.safe_load(frontmatter_text) or {}
            if not isinstance(raw, dict):
                raise InvalidSkillError(f"Skill frontmatter must be a mapping: {path}")
            spec = SkillSpec(
                name=raw.get("name"),
                description=raw.get("description"),
                allowed_tools=raw.get("allowed-tools", []),
            )
            return ActiveSkill(**spec.model_dump(), instructions=instructions.strip())
        except (ValidationError, TypeError) as exc:
            raise InvalidSkillError(f"Invalid skill {path}: {exc}") from exc

    def specs(self) -> list[SkillSpec]:
        return [
            SkillSpec(
                name=skill.name,
                description=skill.description,
                allowed_tools=skill.allowed_tools,
            )
            for skill in self._skills.values()
        ]

    def activate(self, name: str) -> ActiveSkill:
        try:
            return self._skills[name]
        except KeyError as exc:
            raise KeyError(f"Unknown skill: {name}") from exc
