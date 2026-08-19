"""Deterministic scientific-evidence role and section-quality policy.

This module does not generate claims. It classifies already retrieved source text so
compound questions can reserve space for direct support, methodological limitations,
and contradictory/alternative explanations without promoting hypotheses or methods
paragraphs to empirical findings.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag.models import EvidenceRole, QueryAspect

_HYPOTHESIS_RE = re.compile(
    r"\b(?:we expected|we hypothesi[sz]ed|we predicted|we anticipated|"
    r"the aim of (?:the )?(?:present )?study was to determine whether|"
    r"we sought to determine whether)\b",
    re.I,
)
_RESULT_RE = re.compile(
    r"\b(?:we found|results? (?:show|showed|demonstrate|demonstrated|indicate|indicated)|"
    r"was observed|were observed|significantly|did not elicit|no .* effect|"
    r"our data|our findings)\b",
    re.I,
)
_LIMITATION_RE = re.compile(
    r"\b(?:single[- ]subject|single participant|individual[- ]level|"
    r"individual participant|within-subject reliability|test[- ]retest|reliability|"
    r"trial count|number of trials|signal[- ]to[- ]noise|signal to noise|"
    r"individual variability|limited generalizability|cannot generalize|"
    r"limitation|caution|underpowered|sample size)\b",
    re.I,
)
_CONTRADICTION_RE = re.compile(
    r"\b(?:did not elicit (?:an? )?n400|no n400 effect|rather than (?:an? )?n400|"
    r"only (?:a )?p600|interpretation .* as (?:an? )?n400 appears implausible|"
    r"unlikely to (?:be|reflect) (?:an? )?n400|alternative (?:explanation|interpretation)|"
    r"early negativity|p600 effect)\b",
    re.I,
)
_DIRECT_UI_RE = re.compile(
    r"\b(?:graphical user interface|user interface|human-computer interaction|hci|ui|"
    r"visual interface|interface error|interface design|design flaw|user experience|"
    r"interaction error|user expectation violation|expectation violation|human-machine interaction)\b",
    re.I,
)
_VISUAL_SEMANTIC_RE = re.compile(
    r"\b(?:visual semantic|semantic incongruit|semantic violation|incongruent action|"
    r"visual processing|picture|scene|action representation)\b",
    re.I,
)
_COMPONENT_RE = re.compile(
    r"\b(?:eeg|erp|errp|error potential|n400|n2|n200|p1|p100|n1|n100|p2|"
    r"p3|p300|p3a|p3b|lpc|theta|alpha|ersp|tfr|time[- ]frequency|semantic)\b",
    re.I,
)


def infer_claim_context(section_title: str | None, text: str) -> str:
    """Return a conservative section/claim context label."""

    section = (section_title or "").casefold()
    if _HYPOTHESIS_RE.search(text):
        return "hypothesis"
    if any(term in section for term in ("result", "finding")):
        return "result"
    if any(term in section for term in ("discussion", "conclusion")):
        return "discussion"
    if any(term in section for term in ("method", "participant", "material", "procedure")):
        return "method"
    if any(term in section for term in ("limitation", "caveat")):
        return "limitation"
    if any(term in section for term in ("introduction", "background", "review")):
        return "background"
    if _RESULT_RE.search(text):
        return "result"
    return "background"


def classify_evidence_role(text: str, section_title: str | None = None) -> EvidenceRole:
    """Classify a passage as support, limitation, contradiction, or background."""

    if _CONTRADICTION_RE.search(text):
        return EvidenceRole.CONTRADICTION
    if _LIMITATION_RE.search(text) or "limitation" in (section_title or "").casefold():
        return EvidenceRole.LIMITATION
    context = infer_claim_context(section_title, text)
    if context in {"result", "discussion"}:
        return EvidenceRole.SUPPORT
    return EvidenceRole.BACKGROUND


def section_quality_weight(section_title: str | None, text: str) -> float:
    """Prefer empirical results/discussion over methods and hypotheses."""

    context = infer_claim_context(section_title, text)
    return {
        "result": 1.0,
        "discussion": 0.98,
        "limitation": 0.95,
        "background": 0.70,
        "method": 0.45,
        "hypothesis": 0.35,
    }.get(context, 0.70)


def aspect_hits_for_text(
    text: str,
    requested_aspects: Sequence[QueryAspect],
    *,
    section_title: str | None = None,
) -> list[QueryAspect]:
    """Return evidence-role aspects directly supported by passage content."""

    hits: list[QueryAspect] = []
    role = classify_evidence_role(text, section_title)
    for aspect in requested_aspects:
        if aspect is QueryAspect.DIRECT_SUPPORT:
            if _COMPONENT_RE.search(text) and (
                _DIRECT_UI_RE.search(text) or _VISUAL_SEMANTIC_RE.search(text)
            ):
                hits.append(aspect)
        elif aspect is QueryAspect.SINGLE_SUBJECT_LIMITATION:
            if _LIMITATION_RE.search(text):
                hits.append(aspect)
        elif aspect is QueryAspect.ALTERNATIVE_EXPLANATION:
            if role is EvidenceRole.CONTRADICTION:
                hits.append(aspect)
    return hits


def has_direct_ui_evidence(texts: Sequence[str]) -> bool:
    return any(
        _COMPONENT_RE.search(text)
        and (_DIRECT_UI_RE.search(text) or _VISUAL_SEMANTIC_RE.search(text))
        for text in texts
    )
