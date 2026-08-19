"""Query-time and future-build sanity checks for known EEG assertion ambiguities."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from rag.models import EvidenceAssertion

_STATISTICAL_BETA_RE = re.compile(
    r"(?:\\beta|β|\bbeta\b).{0,80}(?:coefficient|estimate|posterior|credible interval|cri|p\s*\()|"
    r"(?:coefficient|estimate|posterior|credible interval|cri|p\s*\().{0,80}(?:\\beta|β|\bbeta\b)",
    re.IGNORECASE,
)
_BAND_EVIDENCE_RE = re.compile(
    r"\b(?:beta band|beta power|beta activity|beta oscillation|beta rhythm|"
    r"13\s*[-–]\s*30\s*hz|frequency band|spectral power)\b",
    re.IGNORECASE,
)
_STATISTICAL_POSTERIOR_RE = re.compile(
    r"\bposterior\s+(?:favouring|favoring|probability|distribution|estimate|mean|median|interval)\b",
    re.IGNORECASE,
)
_NEURAL_POSTERIOR_RE = re.compile(
    r"\b(?:posterior scalp|posterior electrode|posterior region|posterior cortex|"
    r"posterior parietal|posterior temporal|occipital|parietal|p[z0-9])\b",
    re.IGNORECASE,
)


def invalid_assertion_reasons(payload: EvidenceAssertion | Mapping[str, Any]) -> list[str]:
    """Return deterministic reasons for rejecting a known false-positive assertion."""

    if isinstance(payload, EvidenceAssertion):
        data = payload.model_dump(mode="python")
    else:
        data = dict(payload)

    evidence = str(data.get("evidence_text") or "")
    component = str(data.get("erp_component_or_band") or "").strip().casefold()
    subject = str(data.get("subject") or "").strip().casefold()
    object_value = str(data.get("object") or "").strip().casefold()
    roi = str(data.get("electrode_or_roi") or "").strip().casefold()
    predicate = str(data.get("predicate") or "").strip().casefold()

    reasons: list[str] = []
    beta_claim = component == "beta" or subject == "beta" or object_value == "beta"
    if beta_claim and _STATISTICAL_BETA_RE.search(evidence) and not _BAND_EVIDENCE_RE.search(evidence):
        reasons.append("STATISTICAL_BETA_NOT_EEG_BAND")

    posterior_localization = (
        predicate in {"localized_to", "observed_over", "observed_in"}
        and ("posterior" in roi or object_value == "posterior")
    )
    if (
        posterior_localization
        and _STATISTICAL_POSTERIOR_RE.search(evidence)
        and not _NEURAL_POSTERIOR_RE.search(evidence)
    ):
        reasons.append("BAYESIAN_POSTERIOR_NOT_NEURAL_LOCATION")

    return reasons


def is_invalid_assertion(payload: EvidenceAssertion | Mapping[str, Any]) -> bool:
    return bool(invalid_assertion_reasons(payload))


def filter_sane_assertions(assertions: list[EvidenceAssertion]) -> list[EvidenceAssertion]:
    """Drop known false positives without mutating persisted graph data."""

    return [assertion for assertion in assertions if not is_invalid_assertion(assertion)]
