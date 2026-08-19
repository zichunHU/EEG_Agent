"""Deterministic rule-coverage analysis for assertion supplementation."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from rag.models import Entity, EntityType, EvidenceAssertion, Passage

_TIME_RE = re.compile(
    r"(?<!\d)-?\d{1,4}(?:\.\d+)?\s*(?:ms|msec|milliseconds?|s|sec|seconds?)?"
    r"\s*(?:-|–|—|to|and)\s*-?\d{1,4}(?:\.\d+)?\s*"
    r"(?:ms|msec|milliseconds?|s|sec|seconds?)\b",
    re.I,
)
_ELECTRODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Fp[12z]?|AF\d+|F(?:p)?[12345678z]|FC[123456z]?|"
    r"C[123456z]|CP[123456z]?|P[12345678z]|PO[3478z]?|O[12z]?|T[345678]|"
    r"TP[78910]+)(?![A-Za-z0-9])",
    re.I,
)
_TOPOGRAPHY_RE = re.compile(
    r"\b(fronto-?central|centro-?parietal|fronto-?parietal|midline|frontal|"
    r"central|parietal|posterior|occipital|temporal|anterior|scalp|roi)\b",
    re.I,
)
_ELECTRODE_CONTEXT_RE = re.compile(
    r"\b(?:electrodes?|channels?|sites?|scalp|topograph(?:y|ic|ical)?|roi)\b",
    re.I,
)
_ANATOMICAL_REGION_RE = re.compile(
    r"\b(?:cortex|cortical|lobe|gyrus|sulcus|cingulate|hippocamp(?:us|al)|"
    r"amygdala|insula|thalamus|prefrontal|brain region|neural generator|"
    r"source locali[sz](?:ation|ed)?)\b",
    re.I,
)
_CONDITION_RE = re.compile(
    r"\b(?:versus|vs\.?|compared with|relative to|than|difference between)\b",
    re.I,
)
_ASSOCIATION_RE = re.compile(
    r"\b(?:associated with|correlat(?:ed|ion)|predict(?:ed|s)|related to)\b",
    re.I,
)
_PARAMETER_RE = re.compile(r"\b(?:parameter|setting|threshold|sampling rate|filter)\b", re.I)
_STEP_RE = re.compile(r"\b(?:step|then|next|followed by|procedure|pipeline)\b", re.I)


class RuleCoverageResult(BaseModel):
    sufficient: bool
    expected_predicates: list[str] = Field(default_factory=list)
    extracted_predicates: list[str] = Field(default_factory=list)
    missing_predicates: list[str] = Field(default_factory=list)
    supplement_reasons: list[str] = Field(default_factory=list)
    priority_score: float = Field(default=0.0, ge=0.0, le=1.0)


class RuleCoverageAnalyzer:
    """Infer relations explicitly signaled by a passage and compare rule output."""

    def analyze(
        self,
        passage: Passage,
        entities: Sequence[Entity],
        assertions: Sequence[EvidenceAssertion],
    ) -> RuleCoverageResult:
        text = passage.text
        entity_types = {entity.entity_type for entity in entities}
        expected: set[str] = set()
        if _TIME_RE.search(text) or EntityType.TIME_WINDOW in entity_types:
            expected.add("occurs_within")
        # Electrode/scalp distributions are observation locations, not cortical
        # source localizations. Treat them as ``observed_over`` so rule coverage
        # does not request an LLM to invent a ``localized_to`` relation.
        if (
            _ELECTRODE_RE.search(text)
            or _TOPOGRAPHY_RE.search(text)
            or _ELECTRODE_CONTEXT_RE.search(text)
            or EntityType.ELECTRODE_OR_ROI in entity_types
        ):
            expected.add("observed_over")
        # ``localized_to`` is reserved for literal anatomical/source language.
        if _ANATOMICAL_REGION_RE.search(text):
            expected.add("localized_to")
        if EntityType.PARADIGM in entity_types:
            expected.add("observed_in")
        if _CONDITION_RE.search(text) and EntityType.CONDITION in entity_types:
            expected.add("differs_between")
        if _ASSOCIATION_RE.search(text) and entity_types & {
            EntityType.COGNITIVE_PROCESS,
            EntityType.MEASUREMENT,
            EntityType.SIGNAL_FEATURE,
        }:
            expected.add("associated_with")
        if EntityType.TOOL_FUNCTION in entity_types and _PARAMETER_RE.search(text):
            expected.add("has_parameter")
        if EntityType.TOOL_FUNCTION in entity_types and _STEP_RE.search(text):
            expected.add("has_step")

        extracted = {assertion.predicate for assertion in assertions}
        missing = sorted(expected - extracted)
        reasons = [f"missing_{predicate}" for predicate in missing]
        if not assertions and expected:
            reasons.insert(0, "no_grounded_rule_assertion")
        # Missing relations dominate; a small density term allows deterministic
        # ordering when a configured model budget cannot cover every passage.
        density = min(0.25, len(expected) * 0.04)
        score = min(1.0, len(missing) * 0.22 + density + (0.12 if not assertions else 0.0))
        return RuleCoverageResult(
            sufficient=not missing,
            expected_predicates=sorted(expected),
            extracted_predicates=sorted(extracted),
            missing_predicates=missing,
            supplement_reasons=reasons,
            priority_score=score,
        )
