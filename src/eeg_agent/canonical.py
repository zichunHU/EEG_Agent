"""Canonical JSON and immutable approval-policy fingerprints."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize a JSON-compatible value deterministically for audit hashes."""

    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def review_execution_config(
    *,
    proposal: dict[str, Any],
    selected_candidate_ids: list[str],
    config_overrides: dict[str, Any],
) -> dict[str, Any]:
    """Return the exact reviewed policy payload, independent of display ordering."""

    return {
        "proposal": proposal,
        "selected_candidate_ids": sorted(selected_candidate_ids),
        "config_overrides": config_overrides,
    }


def review_execution_hash(
    *,
    proposal: dict[str, Any],
    selected_candidate_ids: list[str],
    config_overrides: dict[str, Any],
) -> str:
    return canonical_hash(
        review_execution_config(
            proposal=proposal,
            selected_candidate_ids=selected_candidate_ids,
            config_overrides=config_overrides,
        )
    )
