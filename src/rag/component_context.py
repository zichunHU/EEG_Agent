"""Query-time ERP component and subtype constraints.

The policy is intentionally deterministic and runs only at query time. It does
not change persisted entities, assertions, embeddings, or the property graph,
so deploying or tuning it does not require ``rag build`` or
``rag rebuild-graph``.

Unlike the original P300-only implementation, this module covers every ERP
component in the bundled EEG alias registry and can detect more than one
component in the same candidate passage. Multi-label detection is important for
sentences that discuss overlapping components (for example N400 and P600).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from rag.models import ComponentContext


@dataclass(frozen=True)
class ComponentIntent:
    """Preferred, compatible, and disfavored component contexts for a query."""

    preferred: ComponentContext | None = None
    compatible: tuple[ComponentContext, ...] = ()
    disfavored: tuple[ComponentContext, ...] = ()
    strict: bool = False


class ComponentMatchKind(StrEnum):
    """Relationship between a query intent and a candidate's component labels."""

    EXACT = "exact"
    COMPATIBLE = "compatible"
    MISMATCH = "mismatch"
    UNLABELED = "unlabeled"


_BOUNDARY_LEFT = r"(?<![A-Za-z0-9])"
_BOUNDARY_RIGHT = r"(?![A-Za-z0-9])"


def _rx(pattern: str, *, ignore_case: bool = True) -> re.Pattern[str]:
    flags = re.IGNORECASE if ignore_case else 0
    return re.compile(pattern, flags)


# P300/P3 family markers.
_P300_RE = _rx(rf"{_BOUNDARY_LEFT}(?:p300|p3){_BOUNDARY_RIGHT}")
_ODDBALL_RE = _rx(
    rf"{_BOUNDARY_LEFT}oddball{_BOUNDARY_RIGHT}|奇异刺激|稀有刺激|奇异范式"
)
_NOGO_RE = _rx(
    rf"{_BOUNDARY_LEFT}(?:no[- ]?go|nogo|response inhibition|inhibitory control)"
    rf"{_BOUNDARY_RIGHT}|不反应刺激|反应抑制|抑制控制"
)
_P3A_RE = _rx(
    rf"{_BOUNDARY_LEFT}(?:p3a|novelty p3|novel p300|novel p3|"
    rf"novel distract(?:or|er)){_BOUNDARY_RIGHT}|新异刺激|新奇刺激|新异P3|新奇P3"
)
_P3B_EXPLICIT_RE = _rx(
    rf"{_BOUNDARY_LEFT}(?:p3b|p300b|target p3|target p300|parietal p3|"
    rf"parietal p300){_BOUNDARY_RIGHT}|目标P300|靶P300|目标P3|靶P3"
)
_TARGET_MARKER_RE = _rx(
    rf"{_BOUNDARY_LEFT}(?:target stimulus|target stimuli|rare target)"
    rf"{_BOUNDARY_RIGHT}|目标刺激|靶刺激"
)
_NOVELTY_MARKER_RE = _rx(
    rf"{_BOUNDARY_LEFT}(?:novel stimulus|novel stimuli|novel distract(?:or|er))"
    rf"{_BOUNDARY_RIGHT}|新异刺激|新奇刺激"
)


# Generic ERP component markers. Specific forms are tested before their parent
# forms, so N2pc is not reduced to N2/N200 and P3a/P3b are not reduced to P3.
_COMPONENT_PATTERNS: tuple[tuple[ComponentContext, re.Pattern[str]], ...] = (
    (
        ComponentContext.N2PC,
        _rx(rf"{_BOUNDARY_LEFT}n2pc{_BOUNDARY_RIGHT}|后部对侧N2|对侧N2"),
    ),
    (
        ComponentContext.P100,
        _rx(rf"{_BOUNDARY_LEFT}(?:p100|p1){_BOUNDARY_RIGHT}|P100成分|P1成分"),
    ),
    (
        ComponentContext.N100,
        _rx(rf"{_BOUNDARY_LEFT}(?:n100|n1){_BOUNDARY_RIGHT}|N100成分|N1成分"),
    ),
    (
        ComponentContext.N200,
        _rx(rf"{_BOUNDARY_LEFT}(?:n200|n2){_BOUNDARY_RIGHT}|N200成分|N2成分"),
    ),
    (
        ComponentContext.N400,
        _rx(rf"{_BOUNDARY_LEFT}n400{_BOUNDARY_RIGHT}|N400成分"),
    ),
    (
        ComponentContext.P600,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:p600|syntactic positive shift|sps|"
            rf"late positive component|lpc){_BOUNDARY_RIGHT}|P600成分|句法正漂移"
        ),
    ),
    (
        ComponentContext.MMN,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:mmn|mismatch negativity|mismatch response)"
            rf"{_BOUNDARY_RIGHT}|失匹配负波|错配负波"
        ),
    ),
    (
        ComponentContext.ERN,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:ern|error[- ]related negativity|error negativity)"
            rf"{_BOUNDARY_RIGHT}|错误相关负波|错误负波"
        ),
    ),
    (
        ComponentContext.LRP,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:lrp|lateralized readiness potential)"
            rf"{_BOUNDARY_RIGHT}|侧化准备电位"
        ),
    ),
    (
        ComponentContext.CNV,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:cnv|contingent negative variation)"
            rf"{_BOUNDARY_RIGHT}|关联性负变|条件负变"
        ),
    ),
    (
        ComponentContext.FRN,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:frn|feedback[- ]related negativity|feedback negativity)"
            rf"{_BOUNDARY_RIGHT}|反馈相关负波|反馈负波"
        ),
    ),
    (
        ComponentContext.REWP,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:rewp|reward positivity)"
            rf"{_BOUNDARY_RIGHT}|奖赏正波|奖励正波"
        ),
    ),
    (
        ComponentContext.LPP,
        _rx(
            rf"{_BOUNDARY_LEFT}(?:lpp|late positive potential)"
            rf"{_BOUNDARY_RIGHT}|晚期正电位"
        ),
    ),
)

# Case-sensitive short alias. Matching lowercase "ne" would create many false
# positives in English prose, so it is handled separately.
_ERN_NE_RE = _rx(rf"{_BOUNDARY_LEFT}Ne{_BOUNDARY_RIGHT}", ignore_case=False)

_P300_FAMILY = frozenset(
    {
        ComponentContext.GENERIC_P300,
        ComponentContext.TARGET_P3B,
        ComponentContext.NOGO_P3,
        ComponentContext.NOVELTY_P3A,
    }
)

_ALL_COMPONENT_CONTEXTS = frozenset(
    context for context in ComponentContext if context is not ComponentContext.UNKNOWN
)

# Deterministic primary-label order used only by the backward-compatible
# single-label helper and metadata display. Scoring uses all detected labels.
_CONTEXT_PRIORITY: tuple[ComponentContext, ...] = (
    ComponentContext.NOGO_P3,
    ComponentContext.NOVELTY_P3A,
    ComponentContext.TARGET_P3B,
    ComponentContext.GENERIC_P300,
    ComponentContext.N2PC,
    ComponentContext.P100,
    ComponentContext.N100,
    ComponentContext.N200,
    ComponentContext.N400,
    ComponentContext.P600,
    ComponentContext.MMN,
    ComponentContext.ERN,
    ComponentContext.LRP,
    ComponentContext.CNV,
    ComponentContext.FRN,
    ComponentContext.REWP,
    ComponentContext.LPP,
)


def classify_component_contexts(text: str) -> tuple[ComponentContext, ...]:
    """Return every ERP component context explicitly supported by ``text``.

    P300 subtype markers are resolved before the generic P300 label. A passage
    may legitimately receive multiple labels when it compares or discusses
    overlapping ERP components.
    """

    detected: set[ComponentContext] = set()

    p3a = bool(_P3A_RE.search(text))
    p3b = bool(_P3B_EXPLICIT_RE.search(text))
    generic_p300 = bool(_P300_RE.search(text))
    nogo_p3 = generic_p300 and bool(_NOGO_RE.search(text))
    target_p3 = generic_p300 and bool(_TARGET_MARKER_RE.search(text))
    novelty_p3 = generic_p300 and bool(_NOVELTY_MARKER_RE.search(text))

    if nogo_p3:
        detected.add(ComponentContext.NOGO_P3)
    if p3a or novelty_p3:
        detected.add(ComponentContext.NOVELTY_P3A)
    if p3b or target_p3:
        detected.add(ComponentContext.TARGET_P3B)
    if generic_p300 and not (nogo_p3 or p3a or novelty_p3 or p3b or target_p3):
        detected.add(ComponentContext.GENERIC_P300)

    for context, pattern in _COMPONENT_PATTERNS:
        if pattern.search(text):
            detected.add(context)
    if _ERN_NE_RE.search(text):
        detected.add(ComponentContext.ERN)

    return tuple(context for context in _CONTEXT_PRIORITY if context in detected)


def classify_component_context(text: str) -> ComponentContext:
    """Return one primary context for backward-compatible metadata consumers."""

    contexts = classify_component_contexts(text)
    return contexts[0] if contexts else ComponentContext.UNKNOWN


def infer_component_intent(query: str) -> ComponentIntent:
    """Infer an ERP component or P300 subtype constraint without an LLM.

    * Explicit P3a/P3b/no-go P3 requests are strict within the P300 family.
    * Generic P300 in an Oddball context softly prefers target/P3b evidence.
    * Generic P300 outside Oddball accepts all P300-family subtypes while
      demoting passages that mention only another ERP component.
    * Every other recognized ERP component receives cross-component filtering.
    * Multi-component comparison questions are left unconstrained because a
      single preferred label would incorrectly suppress one side of the query.
    """

    contexts = classify_component_contexts(query)
    unique = set(contexts)
    if not unique:
        return ComponentIntent()

    # More than one independently requested component usually means a comparison
    # or overlap question; do not force a single preferred component.
    families = {
        "p300" if context in _P300_FAMILY else context.value
        for context in unique
    }
    p300_subtypes = unique.intersection(
        {
            ComponentContext.TARGET_P3B,
            ComponentContext.NOGO_P3,
            ComponentContext.NOVELTY_P3A,
        }
    )
    if len(families) > 1 or len(p300_subtypes) > 1:
        return ComponentIntent()

    if ComponentContext.NOGO_P3 in unique:
        preferred = ComponentContext.NOGO_P3
        compatible = (ComponentContext.GENERIC_P300,)
        return ComponentIntent(
            preferred=preferred,
            compatible=compatible,
            disfavored=_disfavored(preferred, compatible),
            strict=True,
        )

    if ComponentContext.NOVELTY_P3A in unique:
        preferred = ComponentContext.NOVELTY_P3A
        compatible = (ComponentContext.GENERIC_P300,)
        return ComponentIntent(
            preferred=preferred,
            compatible=compatible,
            disfavored=_disfavored(preferred, compatible),
            strict=True,
        )

    if ComponentContext.TARGET_P3B in unique:
        preferred = ComponentContext.TARGET_P3B
        compatible = (ComponentContext.GENERIC_P300,)
        return ComponentIntent(
            preferred=preferred,
            compatible=compatible,
            disfavored=_disfavored(preferred, compatible),
            strict=True,
        )

    if ComponentContext.GENERIC_P300 in unique:
        if _ODDBALL_RE.search(query):
            preferred = ComponentContext.TARGET_P3B
            compatible = (ComponentContext.GENERIC_P300,)
            return ComponentIntent(
                preferred=preferred,
                compatible=compatible,
                disfavored=_disfavored(preferred, compatible),
                strict=False,
            )
        preferred = ComponentContext.GENERIC_P300
        compatible = tuple(
            context for context in _CONTEXT_PRIORITY if context in _P300_FAMILY and context is not preferred
        )
        return ComponentIntent(
            preferred=preferred,
            compatible=compatible,
            disfavored=_disfavored(preferred, compatible),
            strict=False,
        )

    preferred = contexts[0]
    return ComponentIntent(
        preferred=preferred,
        compatible=(),
        disfavored=_disfavored(preferred, ()),
        strict=False,
    )


def component_match_kind(
    intent: ComponentIntent,
    actual_contexts: tuple[ComponentContext, ...] | list[ComponentContext],
) -> ComponentMatchKind:
    """Classify how a candidate's labels relate to the query intent."""

    if intent.preferred is None:
        return ComponentMatchKind.UNLABELED
    actual = set(actual_contexts)
    if intent.preferred in actual:
        return ComponentMatchKind.EXACT
    if actual.intersection(intent.compatible):
        return ComponentMatchKind.COMPATIBLE
    if actual.intersection(intent.disfavored):
        return ComponentMatchKind.MISMATCH
    return ComponentMatchKind.UNLABELED


def _disfavored(
    preferred: ComponentContext,
    compatible: tuple[ComponentContext, ...],
) -> tuple[ComponentContext, ...]:
    excluded = {preferred, *compatible}
    return tuple(
        context for context in _CONTEXT_PRIORITY if context in _ALL_COMPONENT_CONTEXTS and context not in excluded
    )
