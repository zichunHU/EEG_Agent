"""Literature-facing aliases for run-internal paradigm and condition identifiers.

The EEG workbench intentionally keeps stable machine identifiers such as
``sub03-ui`` and ``semantic_error``.  Papers rarely use those identifiers.  This
module provides a small deterministic translation layer used only by RAG query
construction and evidence matching; it never changes EEG event semantics,
analysis plans, or statistical results.
"""

from __future__ import annotations

from collections.abc import Iterable

_PARADIGM_ALIASES: dict[str, tuple[str, ...]] = {
    "sub03-ui": (
        "user interface error experiment",
        "user interface",
        "graphical user interface",
        "human-computer interaction",
        "HCI",
        "visual interface",
        "interface design error",
        "interface design flaw",
        "user expectation violation",
    ),
    "p300-oddball": (
        "P300 oddball",
        "oddball task",
        "visual oddball",
        "target detection task",
        "target versus standard",
    ),
}


_CONDITION_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "sub03-ui": {
        "correct_ui": (
            "correct interface",
            "normal interface",
            "expected interface",
            "control interface",
            "congruent interface",
        ),
        "semantic_error": (
            "semantic error",
            "semantic violation",
            "semantic incongruity",
            "semantic mismatch",
            "semantically incongruent",
            "expectancy violation",
        ),
        "attribute_error": (
            "attribute error",
            "attribute violation",
            "feature mismatch",
            "property mismatch",
            "interface attribute inconsistency",
        ),
        "structure_error": (
            "structural error",
            "structural violation",
            "layout inconsistency",
            "interface structure violation",
            "interface layout error",
        ),
        "missing_information": (
            "missing information",
            "information omission",
            "missing element",
            "incomplete information",
            "omission error",
        ),
        "all_errors": (
            "interface error",
            "interface violation",
            "interface design flaw",
            "user interface error",
        ),
    },
    "p300-oddball": {
        "target": (
            "target condition",
            "rare target",
            "oddball target",
        ),
        "standard": (
            "standard condition",
            "frequent standard",
            "non-target standard",
        ),
    },
}


def _humanize(identifier: str) -> str:
    return " ".join(identifier.replace("-", "_").split("_")).strip()


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = " ".join(str(value).split()).strip()
        key = normalized.casefold()
        if not normalized or key in seen:
            continue
        seen.add(key)
        result.append(normalized)
    return result


def paradigm_aliases(paradigm_id: str | None, *, label: str | None = None) -> list[str]:
    """Return literature terms for a run paradigm without changing its ID."""

    if not paradigm_id:
        return _dedupe([label] if label else [])
    return _dedupe(
        [
            paradigm_id,
            _humanize(paradigm_id),
            label or "",
            *_PARADIGM_ALIASES.get(paradigm_id, ()),
        ]
    )


def condition_aliases(
    paradigm_id: str | None,
    condition_id: str,
    *,
    label: str | None = None,
) -> list[str]:
    """Return literature terms for one run condition identifier."""

    mapped = _CONDITION_ALIASES.get(paradigm_id or "", {}).get(condition_id, ())
    return _dedupe([condition_id, _humanize(condition_id), label or "", *mapped])


def condition_alias_map(
    paradigm_id: str | None,
    conditions: Iterable[str],
    *,
    labels: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    labels = labels or {}
    return {
        condition: condition_aliases(
            paradigm_id,
            condition,
            label=labels.get(condition),
        )
        for condition in _dedupe(conditions)
    }


def aliases_for_conditions(
    mapping: dict[str, list[str]],
    conditions: Iterable[str],
) -> list[str]:
    """Flatten aliases only for the requested/focused condition IDs."""

    values: list[str] = []
    for condition in conditions:
        values.extend(mapping.get(condition, [condition]))
    return _dedupe(values)
