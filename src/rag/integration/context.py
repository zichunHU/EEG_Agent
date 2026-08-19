"""Build a bounded, run-scoped RAG context from persisted Harness artifacts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from rag.models import RunAnalysisContext

from .literature_aliases import condition_alias_map, paradigm_aliases

_MAX_CONTEXT_ARTIFACT_BYTES = 2 * 1024 * 1024
_MAX_CONTEXT_ITEMS = 12

# RAG/report artifacts are outputs of interpretation. Feeding them back into the
# next retrieval context creates self-referential context drift and can evict the
# actual ERP/TFR/behavior evidence after several RAG calls.
_CONTEXT_EXCLUDED_PREFIXES = (
    "rag_evidence_",
    "rag_raw_evidence_",
    "rag_claim_check_",
    "report_bindings",
    "manifest",
    "provenance",
    "review_decisions",
    "dataset_versions",
)


def _merge_mapping(target: dict[str, Any], value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if len(target) >= 200:
                break
            target[str(key)] = item


def _is_context_candidate(artifact: Any) -> bool:
    path = str(getattr(artifact, "relative_path", ""))
    if not path.endswith(".json"):
        return False
    name = Path(path).name.lower()
    return not name.startswith(_CONTEXT_EXCLUDED_PREFIXES)


def _context_priority(artifact: Any) -> int:
    """Prefer current analytical evidence over generic JSON artifacts.

    Lower values are selected first.  Selection still keeps the latest artifacts
    within each class and is reordered chronologically before merging so newer
    results override older retries deterministically.
    """

    name = Path(str(getattr(artifact, "relative_path", ""))).name.lower()
    is_result = name.endswith("_result.json") or name == "parsed_results.json"
    if is_result and "erp" in name:
        return 0
    if is_result and ("tfr" in name or "time_frequency" in name):
        return 0
    if is_result and "behavior" in name:
        return 0
    if name == "parsed_results.json" or any(
        token in name for token in ("stat", "contrast", "permutation", "bootstrap")
    ):
        return 1
    if any(token in name for token in ("preprocess", "continuous", "ica", "epoch")):
        return 2
    if any(token in name for token in ("qc", "quality", "inspection", "dataset_summary")):
        return 3
    if is_result or "analysis" in name:
        return 4
    return 5


def _select_context_artifacts(artifacts: list[Any]) -> list[Any]:
    candidates = [artifact for artifact in artifacts if _is_context_candidate(artifact)]
    # Pick high-value classes first, choosing newest artifacts within a class.
    ranked = sorted(
        candidates,
        key=lambda artifact: (
            _context_priority(artifact),
            -artifact.created_at.timestamp(),
        ),
    )[:_MAX_CONTEXT_ITEMS]
    # Merge oldest -> newest so the latest retry/version wins for duplicate keys.
    return sorted(ranked, key=lambda artifact: artifact.created_at)


async def _read_json(path: Path) -> dict[str, Any] | None:
    def read_payload() -> object:
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size > _MAX_CONTEXT_ARTIFACT_BYTES
        ):
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        payload = await asyncio.to_thread(read_payload)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


async def build_run_analysis_context(context: Any) -> RunAnalysisContext:
    """Project trusted run artifacts into the versioned RAG context contract.

    The Planner supplies only a query. Existing EEG/statistical observations are
    loaded from run-scoped immutable artifacts so the model does not have to
    retype or hallucinate experiment context. RAG/report outputs are deliberately
    excluded to keep follow-up retrieval grounded in the underlying analyses.
    """

    run = await context.repository.get_run(context.run_id)
    artifacts = await context.repository.list_artifacts(context.run_id)
    selected = _select_context_artifacts(artifacts)

    erp_results: dict[str, Any] = {}
    tfr_results: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    preprocessing: dict[str, Any] = {}
    behavioral_results: dict[str, Any] = {}
    data_quality: dict[str, Any] = {}
    electrodes_or_rois: set[str] = set()
    time_windows: set[str] = set()
    conditions: set[str] = set(run.goal.constraints.event_mapping.values())

    for artifact in selected:
        path = context.workspace.resolve_relative(context.run_id, artifact.relative_path)
        payload = await _read_json(path)
        if payload is None:
            continue
        name = Path(artifact.relative_path).name.lower()
        if "erp" in name:
            _merge_mapping(erp_results, payload)
        elif "tfr" in name or "time_frequency" in name:
            _merge_mapping(tfr_results, payload)
        elif "behavior" in name:
            _merge_mapping(behavioral_results, payload)
        elif any(token in name for token in ("preprocess", "continuous", "ica", "epoch")):
            _merge_mapping(preprocessing, payload)
        elif any(token in name for token in ("qc", "quality", "inspection", "dataset_summary")):
            _merge_mapping(data_quality, payload)
        elif any(token in name for token in ("result", "stat", "analysis")):
            _merge_mapping(statistics, payload)

        facts = payload.get("statistical_facts")
        if isinstance(facts, list):
            for fact in facts[:200]:
                if not isinstance(fact, dict):
                    continue
                fact_conditions = fact.get("conditions", [])
                if isinstance(fact_conditions, list):
                    conditions.update(str(item) for item in fact_conditions)
                fact_channels = fact.get("channel_or_roi", [])
                if isinstance(fact_channels, list):
                    electrodes_or_rois.update(str(item) for item in fact_channels)
                window = fact.get("time_window_ms")
                if isinstance(window, list) and len(window) == 2:
                    time_windows.add(f"{window[0]}-{window[1]} ms")

        # Native ERP/TFR result schemas do not use ``statistical_facts``. Pull
        # condition identifiers from their result rows so the literature alias
        # map is available to focused report queries.
        component_rows = payload.get("components")
        if isinstance(component_rows, list):
            for row in component_rows[:300]:
                if not isinstance(row, dict):
                    continue
                for key in ("condition", "reference"):
                    value = row.get(key)
                    if value:
                        conditions.add(str(value))
        summary_rows = payload.get("summary")
        if isinstance(summary_rows, list):
            for row in summary_rows[:300]:
                if isinstance(row, dict) and row.get("condition") is not None:
                    conditions.add(str(row["condition"]))

    paradigm_id = (
        run.goal.constraints.paradigm_id
        if run.goal.constraints.paradigm_id != "unconfigured"
        else None
    )
    paradigm_obj = getattr(context, "paradigm", None)
    paradigm_name = getattr(paradigm_obj, "name", None)
    condition_labels = (
        {
            str(condition_id): str(getattr(condition, "label", condition_id))
            for condition_id, condition in getattr(paradigm_obj, "conditions", {}).items()
        }
        if paradigm_obj is not None
        else {}
    )
    event_to_condition = (
        {
            str(code): str(condition_id)
            for condition_id, condition in getattr(paradigm_obj, "conditions", {}).items()
            for code in getattr(condition, "event_codes", [])
        }
        if paradigm_obj is not None
        else {}
    )
    normalized_conditions = sorted(
        {event_to_condition.get(str(value), str(value)) for value in conditions}
    )[:100]

    return RunAnalysisContext(
        run_id=context.run_id,
        paradigm=paradigm_id,
        paradigm_aliases=paradigm_aliases(paradigm_id, label=paradigm_name),
        conditions=normalized_conditions,
        condition_aliases=condition_alias_map(
            paradigm_id,
            normalized_conditions,
            labels=condition_labels,
        ),
        erp_results=erp_results,
        tfr_results=tfr_results,
        statistics=statistics,
        electrodes_or_rois=sorted(electrodes_or_rois)[:100],
        time_windows=sorted(time_windows)[:100],
        preprocessing=preprocessing,
        behavioral_results=behavioral_results,
        data_quality=data_quality,
        source_artifact_ids=[artifact.artifact_id for artifact in selected],
    )
