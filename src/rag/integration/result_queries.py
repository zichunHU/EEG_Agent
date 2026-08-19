"""Legacy deterministic result-specific query helpers.

Production report-boundary orchestration no longer imports this module.  The current
`RunEngine` asks a dedicated LLM query planner to choose literature questions from the
actual Run context, then validates only scope/budget metadata.  These helpers remain for
backward compatibility and historical tests; they must not be reintroduced as the
production report gate unless deterministic query planning is explicitly desired.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from eeg_agent.domain import ObservationStatus

from .literature_aliases import condition_aliases, paradigm_aliases


@dataclass(frozen=True, slots=True)
class ResultSpecificRagQuery:
    tag: str
    query: str
    focus_conditions: tuple[str, ...] = ()
    focus_components: tuple[str, ...] = ()
    focus_frequency_bands: tuple[str, ...] = ()
    source: str = "analysis"


def _safe_tag(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return normalized[:120] or "result"


def _latest_result(context: Any, tool_name: str) -> dict[str, Any] | None:
    for step in reversed(list(getattr(context, "steps", []) or [])):
        observation = getattr(step, "observation", None)
        if (
            getattr(getattr(step, "plan", None), "tool_name", None) != tool_name
            or observation is None
            or getattr(observation, "status", None) is not ObservationStatus.SUCCESS
            or not isinstance(getattr(observation, "content", None), dict)
        ):
            continue
        content = observation.content
        result = content.get("result") if isinstance(content.get("result"), dict) else content
        return result if isinstance(result, dict) else None
    return None


def _finite_float(value: Any) -> float | None:
    if not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _format_number(value: float | None, digits: int = 3) -> str:
    return "not available" if value is None else f"{value:.{digits}f}"


def _paradigm_context(
    context: Any,
) -> tuple[str | None, str, list[str], dict[str, str], dict[str, str]]:
    paradigm = getattr(context, "paradigm", None)
    paradigm_id = getattr(paradigm, "paradigm_id", None)
    paradigm_name = getattr(paradigm, "name", None) or paradigm_id or "unconfigured paradigm"
    aliases = paradigm_aliases(paradigm_id, label=paradigm_name)
    condition_labels: dict[str, str] = {}
    event_to_condition: dict[str, str] = {}
    if paradigm is not None:
        for condition_id, condition in getattr(paradigm, "conditions", {}).items():
            condition_labels[str(condition_id)] = str(getattr(condition, "label", condition_id))
            for code in getattr(condition, "event_codes", []) or []:
                event_to_condition[str(code)] = str(condition_id)
    return paradigm_id, paradigm_name, aliases, condition_labels, event_to_condition


def _erp_candidates(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = result.get("components", [])
    if not isinstance(rows, list):
        return []
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        component = str(row.get("component") or "").strip()
        condition = str(row.get("condition") or "").strip()
        reference = str(row.get("reference") or result.get("reference_condition") or "").strip()
        if not component or not condition:
            continue
        effect = _finite_float(row.get("cohens_d"))
        difference = _finite_float(row.get("mean_difference_uv"))
        p_holm = _finite_float(row.get("permutation_p_holm"))
        p_exploratory = _finite_float(row.get("permutation_p_exploratory"))
        # Retrieval priority is descriptive, not inferential: effect size is primary,
        # absolute voltage difference is only a tie-breaker.  A small bonus helps a
        # semantic-error/N400 pair obtain a dedicated query when it exists because
        # literature uses highly stable semantic-incongruity terminology for that pair.
        semantic_bonus = (
            0.18 if ("semantic" in condition.casefold() and component.casefold() == "n400") else 0.0
        )
        score = abs(effect or 0.0) + min(abs(difference or 0.0) / 100.0, 0.25) + semantic_bonus
        candidates.append(
            {
                "component": component,
                "condition": condition,
                "reference": reference,
                "effect": effect,
                "difference": difference,
                "p_holm": p_holm,
                "p_exploratory": p_exploratory,
                "score": score,
            }
        )
    return sorted(
        candidates,
        key=lambda item: (
            float(item["score"]),
            abs(item["effect"] or 0.0),
            abs(item["difference"] or 0.0),
        ),
        reverse=True,
    )


def _select_erp(candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    seen_components: set[str] = set()
    for item in candidates:
        pair = (item["component"].casefold(), item["condition"].casefold())
        if pair in seen_pairs:
            continue
        # Prefer diversity across components until there is no alternative.
        if item["component"].casefold() in seen_components and any(
            other["component"].casefold() not in seen_components
            for other in candidates
            if (other["component"].casefold(), other["condition"].casefold()) not in seen_pairs
        ):
            continue
        selected.append(item)
        seen_pairs.add(pair)
        seen_components.add(item["component"].casefold())
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        for item in candidates:
            pair = (item["component"].casefold(), item["condition"].casefold())
            if pair in seen_pairs:
                continue
            selected.append(item)
            seen_pairs.add(pair)
            if len(selected) >= limit:
                break
    return selected


def _erp_query(
    item: dict[str, Any],
    *,
    paradigm_id: str | None,
    paradigm_name: str,
    paradigm_terms: list[str],
    condition_labels: dict[str, str],
) -> ResultSpecificRagQuery:
    condition = item["condition"]
    reference = item["reference"]
    condition_terms = condition_aliases(
        paradigm_id,
        condition,
        label=condition_labels.get(condition),
    )
    reference_terms = (
        condition_aliases(
            paradigm_id,
            reference,
            label=condition_labels.get(reference),
        )
        if reference
        else []
    )
    p_value = item["p_holm"] if item["p_holm"] is not None else item["p_exploratory"]
    significance = (
        "statistically non-significant in the current run"
        if p_value is not None and p_value >= 0.05
        else "current-run significance must be read from the supplied statistic only"
    )
    tag = _safe_tag(f"erp-{item['component']}-{condition}-vs-{reference or 'none'}")
    query = "\n".join(
        [
            f"RAG_TOPIC_ID: {tag}",
            "Find direct empirical EEG/ERP literature for one observed result; do not search "
            "for every result in the run.",
            f"Paradigm: {paradigm_name}. Literature aliases: {', '.join(paradigm_terms[:8])}.",
            f"Observed contrast: {condition} versus {reference or 'no reference'}. "
            f"Condition aliases: {', '.join(condition_terms[:8])}. "
            f"Reference aliases: {', '.join(reference_terms[:6]) if reference_terms else 'none'}.",
            f"ERP component: {item['component']}. Current-run mean difference = "
            f"{_format_number(item['difference'], 2)} microvolts; Cohen's d = "
            f"{_format_number(item['effect'], 3)}; corrected/exploratory p = "
            f"{_format_number(p_value, 3)} ({significance}).",
            "Prioritize direct empirical user-interface/HCI/interface-design evidence, "
            "condition-specific ERP evidence, and component-specific cognitive interpretation. "
            "Useful terms include interface error, interface design flaw, user expectation "
            "violation, error potential/ErrP, semantic violation or semantic incongruity when "
            "applicable.",
            "The literature may explain plausibility or limitations only. It must not convert "
            "this subject's descriptive or "
            "non-significant observation into an established effect or causal mechanism.",
        ]
    )
    return ResultSpecificRagQuery(
        tag=tag,
        query=query,
        focus_conditions=tuple(value for value in (condition, reference) if value),
        focus_components=(item["component"],),
        source="erp",
    )


def _normalize_condition(value: Any, event_to_condition: dict[str, str]) -> str:
    text = str(value or "").strip()
    return event_to_condition.get(text, text)


def _tfr_candidates(
    result: dict[str, Any],
    *,
    reference: str | None,
    event_to_condition: dict[str, str],
) -> list[dict[str, Any]]:
    summary = result.get("summary", [])
    if not isinstance(summary, list) or not summary:
        return []
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in summary:
        if not isinstance(raw, dict):
            continue
        channel = str(raw.get("channel") or "").strip()
        condition = _normalize_condition(raw.get("condition"), event_to_condition)
        if channel and condition:
            rows[(channel, condition)] = raw
    if not rows:
        return []

    candidates: list[dict[str, Any]] = []
    band_keys = sorted(
        {
            key
            for raw in rows.values()
            for key, value in raw.items()
            if key.endswith("_db") and isinstance(value, int | float)
        }
    )
    for (channel, condition), raw in rows.items():
        if reference and condition == reference:
            continue
        reference_row = rows.get((channel, reference)) if reference else None
        for key in band_keys:
            value = _finite_float(raw.get(key))
            if value is None:
                continue
            reference_value = _finite_float(reference_row.get(key)) if reference_row else None
            difference = value - reference_value if reference_value is not None else value
            candidates.append(
                {
                    "channel": channel,
                    "condition": condition,
                    "reference": reference or "",
                    "band": key.removesuffix("_db"),
                    "value": value,
                    "reference_value": reference_value,
                    "difference": difference,
                    "score": abs(difference),
                }
            )
    return sorted(candidates, key=lambda item: float(item["score"]), reverse=True)


def _tfr_query(
    item: dict[str, Any],
    *,
    paradigm_id: str | None,
    paradigm_name: str,
    paradigm_terms: list[str],
    condition_labels: dict[str, str],
) -> ResultSpecificRagQuery:
    condition = item["condition"]
    reference = item["reference"]
    condition_terms = condition_aliases(
        paradigm_id,
        condition,
        label=condition_labels.get(condition),
    )
    reference_terms = (
        condition_aliases(
            paradigm_id,
            reference,
            label=condition_labels.get(reference),
        )
        if reference
        else []
    )
    tag = _safe_tag(f"tfr-{item['band']}-{item['channel']}-{condition}-vs-{reference or 'none'}")
    query = "\n".join(
        [
            f"RAG_TOPIC_ID: {tag}",
            "Find direct empirical EEG time-frequency literature for one observed descriptive "
            "result.",
            f"Paradigm: {paradigm_name}. Literature aliases: {', '.join(paradigm_terms[:8])}.",
            f"Observed contrast: {condition} versus {reference or 'no reference'}. "
            f"Condition aliases: {', '.join(condition_terms[:8])}. "
            f"Reference aliases: {', '.join(reference_terms[:6]) if reference_terms else 'none'}.",
            f"TFR target: {item['band']} band at {item['channel']}. Current-run power = "
            f"{_format_number(item['value'], 2)} dB; reference = "
            f"{_format_number(item['reference_value'], 2)} dB; "
            f"descriptive difference = {_format_number(item['difference'], 2)} dB.",
            "Prioritize direct empirical UI/HCI/interface-error EEG/TFR studies, then "
            "band-specific attention/cognitive-control evidence. This run did not establish a "
            "TFR statistical effect unless a separate statistical artifact says so.",
            "Use the literature as interpretation context only; do not report this descriptive "
            "difference as significant.",
        ]
    )
    return ResultSpecificRagQuery(
        tag=tag,
        query=query,
        focus_conditions=tuple(value for value in (condition, reference) if value),
        focus_frequency_bands=(item["band"],),
        source="tfr",
    )


def build_result_specific_rag_queries(
    context: Any,
    *,
    max_queries: int = 3,
) -> list[ResultSpecificRagQuery]:
    """Return up to ``max_queries`` focused fast-retrieval topics.

    Normal report generation uses two ERP topics plus one TFR topic when both
    analyses exist.  Missing branches simply release their slots to the available
    branch.  A fallback query preserves the non-blocking report gate when analysis
    output is too sparse to derive a contrast.
    """

    max_queries = max(1, min(int(max_queries), 4))
    paradigm_id, paradigm_name, paradigm_terms, labels, event_to_condition = _paradigm_context(
        context
    )
    erp_result = _latest_result(context, "analyze_erp") or {}
    tfr_result = _latest_result(context, "analyze_tfr") or {}

    queries: list[ResultSpecificRagQuery] = []
    erp_candidates = _erp_candidates(erp_result)
    erp_limit = min(2, max_queries)
    for item in _select_erp(erp_candidates, erp_limit):
        queries.append(
            _erp_query(
                item,
                paradigm_id=paradigm_id,
                paradigm_name=paradigm_name,
                paradigm_terms=paradigm_terms,
                condition_labels=labels,
            )
        )

    if len(queries) < max_queries:
        reference = str(erp_result.get("reference_condition") or "").strip() or None
        if reference is None and getattr(context, "paradigm", None) is not None:
            reference = (
                str(getattr(context.paradigm.erp, "reference_condition", "") or "").strip() or None
            )
        tfr_candidates = _tfr_candidates(
            tfr_result,
            reference=reference,
            event_to_condition=event_to_condition,
        )
        if tfr_candidates:
            queries.append(
                _tfr_query(
                    tfr_candidates[0],
                    paradigm_id=paradigm_id,
                    paradigm_name=paradigm_name,
                    paradigm_terms=paradigm_terms,
                    condition_labels=labels,
                )
            )

    if len(queries) < max_queries and erp_candidates:
        selected_tags = {item.tag for item in queries}
        for item in _select_erp(erp_candidates, max_queries):
            candidate = _erp_query(
                item,
                paradigm_id=paradigm_id,
                paradigm_name=paradigm_name,
                paradigm_terms=paradigm_terms,
                condition_labels=labels,
            )
            if candidate.tag in selected_tags:
                continue
            queries.append(candidate)
            selected_tags.add(candidate.tag)
            if len(queries) >= max_queries:
                break

    if not queries:
        tag = "analysis-literature-fallback"
        goal = (
            str(getattr(getattr(context, "run", None), "goal", None).goal)
            if getattr(getattr(context, "run", None), "goal", None)
            else "EEG analysis interpretation"
        )
        queries.append(
            ResultSpecificRagQuery(
                tag=tag,
                query="\n".join(
                    [
                        f"RAG_TOPIC_ID: {tag}",
                        "Find traceable direct empirical EEG literature relevant to the completed "
                        "analysis before report authoring.",
                        f"Analysis goal: {goal}",
                        f"Paradigm: {paradigm_name}. Literature aliases: "
                        f"{', '.join(paradigm_terms[:8])}.",
                        "Prefer direct empirical evidence and explicit limitations. Do not invent "
                        "or infer an effect absent from the current run.",
                    ]
                ),
                source="fallback",
            )
        )

    return queries[:max_queries]
