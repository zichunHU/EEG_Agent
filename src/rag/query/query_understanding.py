"""EEG/ERP-aware multilingual query decomposition for LlamaIndex retrieval.

The analyzer is deliberately deterministic. It enriches a user question with a
small set of auditable English/Chinese variants, but it never invents study
conditions or numeric values that were not present in the question/run context.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag.models import (
    EntityMatch,
    EntityType,
    QueryAspect,
    QueryRoute,
    QueryVariant,
    RunAnalysisContext,
)


class EEGQueryAnalyzer:
    """Create aspect-aware retrieval variants for EEG literature and tool docs."""

    version = "eeg-query-analysis-v5"

    _ASPECT_PATTERNS: dict[QueryAspect, tuple[str, ...]] = {
        QueryAspect.TIME_WINDOW: (
            "时间窗",
            "时窗",
            "潜伏期",
            "峰值时间",
            "latency",
            "time window",
            "peak time",
            "毫秒",
            " ms",
        ),
        QueryAspect.TOPOGRAPHY: (
            "头皮",
            "地形",
            "分布",
            "电极",
            "导联",
            "脑区",
            "topograph",
            "scalp",
            "distribution",
            "electrode",
            "roi",
            "region",
        ),
        QueryAspect.PARADIGM: ("范式", "任务", "paradigm", "task", "oddball"),
        QueryAspect.CONDITION: (
            "条件",
            "比较",
            "差异",
            "condition",
            "contrast",
            "versus",
            " vs ",
        ),
        QueryAspect.MEASUREMENT: (
            "波幅",
            "振幅",
            "功率",
            "相位",
            "连接",
            "amplitude",
            "power",
            "phase",
            "connectivity",
            "coherence",
        ),
        QueryAspect.COGNITIVE_INTERPRETATION: (
            "解释",
            "意义",
            "反映",
            "代表",
            "说明",
            "意味着",
            "机制",
            "认知",
            "认知过程",
            "心理过程",
            "神经过程",
            "什么过程",
            "哪些过程",
            "何种过程",
            "与什么过程相关",
            "功能意义",
            "interpret",
            "reflect",
            "meaning",
            "mechanism",
            "cognitive",
            "cognitive process",
            "functional significance",
            "semantic processing",
            "language processing",
            "information processing",
            "conflict monitoring",
            "cognitive control",
            "context updating",
            "error monitoring",
            "what process",
            "which process",
            "associated with what",
        ),
        QueryAspect.PROCEDURE: (
            "步骤",
            "流程",
            "如何",
            "怎么",
            "procedure",
            "workflow",
            "how to",
        ),
        QueryAspect.PARAMETER: (
            "参数",
            "设置",
            "阈值",
            "截止频率",
            "parameter",
            "setting",
            "threshold",
            "cutoff",
            "filter order",
        ),
        QueryAspect.DATA_QUALITY: (
            "质量",
            "伪迹",
            "噪声",
            "坏导",
            "坏段",
            "artifact",
            "noise",
            "quality",
            "bad channel",
        ),
        QueryAspect.DIRECT_SUPPORT: (
            "用户界面",
            "界面",
            "ui",
            "hci",
            "graphical user interface",
            "human-computer interaction",
            "visual interface",
            "interface design",
            "design flaw",
            "error potential",
            "errp",
            "user experience",
            "expectation violation",
        ),
        QueryAspect.SINGLE_SUBJECT_LIMITATION: (
            "单被试",
            "单个被试",
            "个体水平",
            "单一被试",
            "single-subject",
            "single subject",
            "single participant",
            "individual-level",
            "individual participant",
        ),
        QueryAspect.ALTERNATIVE_EXPLANATION: (
            "替代解释",
            "其他解释",
            "反例",
            "矛盾证据",
            "alternative explanation",
            "alternative interpretation",
            "contradictory evidence",
            "rather than",
        ),
    }

    _ERP_SYNONYMS: dict[str, tuple[str, ...]] = {
        "P300": ("P300", "P3", "P3b"),
        "P3a": ("P3a", "novelty P3", "frontocentral P3"),
        "P3b": ("P3b", "P300", "target P3", "parietal P3"),
        "P100": ("P100", "P1"),
        "N100": ("N100", "N1"),
        "N200": ("N200", "N2"),
        "N2pc": ("N2pc", "posterior contralateral N2"),
        "N400": ("N400",),
        "P600": ("P600", "syntactic positive shift", "late positive component", "LPC"),
        "MMN": ("MMN", "mismatch negativity"),
        "ERN": ("ERN", "error-related negativity", "Ne"),
        "LRP": ("LRP", "lateralized readiness potential"),
        "CNV": ("CNV", "contingent negative variation"),
        "FRN": ("FRN", "feedback-related negativity", "feedback negativity"),
        "RewP": ("RewP", "reward positivity"),
        "LPP": ("LPP", "late positive potential"),
    }

    _PARADIGM_TERMS: dict[str, tuple[str, ...]] = {
        "Oddball": (
            "oddball",
            "target standard",
            "rare target",
            "frequent standard",
            "auditory oddball",
            "visual oddball",
        ),
        "Go/No-Go": ("go/no-go", "go nogo", "response inhibition"),
        "Stroop": ("stroop", "congruent incongruent"),
        "Flanker": ("flanker", "congruent incongruent"),
        "UI/HCI": (
            "graphical user interface",
            "human-computer interaction",
            "user interface",
            "visual interface",
            "interface design",
            "interface design flaw",
            "interface error",
            "user experience",
            "user expectation violation",
            "error potential",
            "ErrP",
            "UI",
            "HCI",
        ),
    }

    def analyze(
        self,
        query: str,
        normalized_query: str,
        route: QueryRoute,
        entity_matches: Sequence[EntityMatch],
        run_context: RunAnalysisContext | None = None,
        *,
        max_variants: int = 8,
    ) -> tuple[list[QueryVariant], list[QueryAspect]]:
        folded = f" {normalized_query.casefold()} "
        aspects = {
            aspect
            for aspect, terms in self._ASPECT_PATTERNS.items()
            if any(term.casefold() in folded for term in terms)
        }
        if self._requests_cognitive_interpretation(
            normalized_query,
            entity_matches,
            route,
        ):
            aspects.add(QueryAspect.COGNITIVE_INTERPRETATION)
        if route is QueryRoute.TOOL_DOCUMENTATION:
            aspects.add(QueryAspect.PROCEDURE)
        if any(
            match.entity_type in {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}
            for match in entity_matches
        ):
            aspects.add(QueryAspect.COMPONENT)

        role_aspects = {
            QueryAspect.DIRECT_SUPPORT,
            QueryAspect.SINGLE_SUBJECT_LIMITATION,
            QueryAspect.ALTERNATIVE_EXPLANATION,
        }
        if aspects.intersection(role_aspects):
            # These evidence-role aspects already encode the component and
            # interpretation intent. Keeping redundant generic aspects would
            # inflate coverage requirements and make a three-part question look
            # like five independent obligations.
            aspects.discard(QueryAspect.COMPONENT)
            aspects.discard(QueryAspect.COGNITIVE_INTERPRETATION)

        variants: list[QueryVariant] = [
            QueryVariant(text=normalized_query, weight=1.0, source="original")
        ]
        canonical_terms = self._canonical_terms(entity_matches)
        role_requested = bool(aspects.intersection(role_aspects))
        # Compound evidence-role questions need one slot per explicit user
        # obligation. With the default four-query budget, reserve the slots for
        # original + direct support + single-subject limitation + alternative
        # explanation instead of spending one on a redundant canonical variant.
        if canonical_terms and not role_requested:
            variants.append(
                QueryVariant(
                    text=" ".join([normalized_query, *canonical_terms]),
                    weight=1.15,
                    source="canonical",
                )
            )

        component_terms = self._component_terms(entity_matches, normalized_query)
        paradigm_terms = self._paradigm_terms(entity_matches, normalized_query, run_context)
        context_terms = self._context_terms(run_context)
        stem = " ".join(dict.fromkeys([*component_terms, *paradigm_terms, *context_terms]))

        # User-requested evidence roles are emitted first so they survive a small
        # max_variants budget. Compound questions must not silently lose the
        # single-subject or alternative-explanation subquery.
        if QueryAspect.DIRECT_SUPPORT in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "graphical user interface UI HCI visual semantic error "
                        "semantic incongruity N400 ERP direct empirical result discussion",
                    ),
                    aspect=QueryAspect.DIRECT_SUPPORT,
                    weight=1.45,
                    source="aspect",
                )
            )
        if QueryAspect.SINGLE_SUBJECT_LIMITATION in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "single-subject single participant individual-level ERP N400 "
                        "reliability detection trial count signal-to-noise individual variability limitations",
                    ),
                    aspect=QueryAspect.SINGLE_SUBJECT_LIMITATION,
                    weight=1.40,
                    source="aspect",
                )
            )
        if QueryAspect.ALTERNATIVE_EXPLANATION in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "semantic incongruity alternative ERP interpretation N400 P600 "
                        "early negativity no N400 effect rather than contradictory evidence",
                    ),
                    aspect=QueryAspect.ALTERNATIVE_EXPLANATION,
                    weight=1.35,
                    source="aspect",
                )
            )

        if QueryAspect.TIME_WINDOW in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "typical latency peak time window post-stimulus onset milliseconds",
                    ),
                    aspect=QueryAspect.TIME_WINDOW,
                    weight=1.35,
                    source="aspect",
                )
            )
        if QueryAspect.TOPOGRAPHY in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "scalp distribution topography maximum midline frontal central parietal "
                        "frontocentral centro-parietal Fz Cz Pz electrode ROI",
                    ),
                    aspect=QueryAspect.TOPOGRAPHY,
                    weight=1.35,
                    source="aspect",
                )
            )
        if QueryAspect.COGNITIVE_INTERPRETATION in aspects:
            process_terms = self._cognitive_process_terms(
                normalized_query,
                component_terms,
                paradigm_terms,
            )
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "functional significance cognitive process mechanism interpretation "
                        "reflects indexes associated with",
                        " ".join(process_terms),
                    ),
                    aspect=QueryAspect.COGNITIVE_INTERPRETATION,
                    weight=1.40,
                    source="aspect",
                )
            )
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "direct evidence explains cognitive functional meaning process",
                        " ".join(process_terms),
                    ),
                    aspect=QueryAspect.COGNITIVE_INTERPRETATION,
                    weight=1.25,
                    source="aspect",
                )
            )
        if QueryAspect.CONDITION in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "condition contrast difference effect",
                        " ".join(self._condition_terms(normalized_query)),
                    ),
                    aspect=QueryAspect.CONDITION,
                    weight=1.20,
                    source="aspect",
                )
            )
        if QueryAspect.MEASUREMENT in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "ERP amplitude latency peak mean amplitude measurement quantification",
                    ),
                    aspect=QueryAspect.MEASUREMENT,
                    weight=1.15,
                    source="aspect",
                )
            )
        if QueryAspect.PROCEDURE in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "EEGLAB ERPLAB procedure workflow menu function command recommended steps",
                    ),
                    aspect=QueryAspect.PROCEDURE,
                    weight=1.25,
                    source="aspect",
                )
            )
        if QueryAspect.PARAMETER in aspects:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "parameter setting recommended default cutoff frequency order window baseline",
                    ),
                    aspect=QueryAspect.PARAMETER,
                    weight=1.25,
                    source="aspect",
                )
            )

        # Definition-style evidence is often the best answer for "typical" ERP
        # questions and is intentionally separate from effect/difference evidence.
        if component_terms and route is QueryRoute.SCIENTIFIC_EVIDENCE:
            variants.append(
                QueryVariant(
                    text=self._join(
                        stem,
                        "ERP component definition typically observed characterized elicited",
                    ),
                    aspect=QueryAspect.COMPONENT,
                    weight=1.3,
                    source="aspect",
                )
            )

        if run_context and context_terms:
            variants.append(
                QueryVariant(
                    text=self._join(normalized_query, " ".join(context_terms)),
                    weight=1.2,
                    source="run_context",
                )
            )

        return (
            self._prioritize_variants(variants, aspects, max_variants),
            sorted(aspects, key=lambda x: x.value),
        )

    def aspect_hits(
        self,
        text: str,
        aspects: Sequence[QueryAspect],
        *,
        component_names: Sequence[str] = (),
        frequency_bands: Sequence[str] = (),
    ) -> list[QueryAspect]:
        folded = f" {text.casefold()} "
        hits: list[QueryAspect] = []
        for aspect in aspects:
            if aspect is QueryAspect.COMPONENT:
                terms: list[str] = []
                for name in component_names:
                    terms.extend(self._ERP_SYNONYMS.get(name, (name,)))
                terms.extend(frequency_bands)
                matched = any(
                    re.search(
                        rf"(?<![A-Za-z0-9]){re.escape(term.casefold())}(?![A-Za-z0-9])",
                        folded,
                    )
                    for term in dict.fromkeys(terms)
                    if term
                )
            elif aspect is QueryAspect.DIRECT_SUPPORT:
                matched = bool(
                    re.search(
                        r"\b(?:user interface|graphical user interface|human-computer interaction|"
                        r"visual interface|interface design|design flaw|interface error|user experience|"
                        r"expectation violation|hci|ui|visual semantic|semantic incongruity)\b",
                        folded,
                    )
                    and re.search(
                        r"\b(?:eeg|erp|errp|error potential|n400|n2|n200|p3|p300|p3b|lpc|"
                        r"theta|alpha|ersp|tfr|time[- ]frequency|semantic)\b",
                        folded,
                    )
                )
            elif aspect is QueryAspect.SINGLE_SUBJECT_LIMITATION:
                matched = bool(
                    re.search(
                        r"\b(?:single[- ]subject|single participant|individual[- ]level|"
                        r"individual participant|reliability|trial count|signal[- ]to[- ]noise|"
                        r"individual variability)\b",
                        folded,
                    )
                )
            elif aspect is QueryAspect.ALTERNATIVE_EXPLANATION:
                matched = bool(
                    re.search(
                        r"\b(?:alternative (?:explanation|interpretation)|rather than|"
                        r"did not elicit|no n400 effect|p600|early negativity|implausible|"
                        r"contradictory evidence)\b",
                        folded,
                    )
                )
            elif aspect is QueryAspect.COGNITIVE_INTERPRETATION:
                target_terms: list[str] = []
                for name in component_names:
                    target_terms.extend(self._ERP_SYNONYMS.get(name, (name,)))
                target_terms.extend(frequency_bands)
                matched = self._has_cognitive_relation_evidence(
                    folded,
                    target_terms,
                )
            elif aspect is QueryAspect.TIME_WINDOW:
                matched = bool(
                    re.search(r"\b\d{2,4}\s*(?:-|–|—|to)\s*\d{2,4}\s*(?:ms|msec)\b", folded)
                    or re.search(r"\b(?:latency|peak)\b", folded)
                )
            elif aspect is QueryAspect.TOPOGRAPHY:
                matched = bool(
                    re.search(
                        r"\b(?:scalp|topograph\w*|parietal|central|frontal|occipital|"
                        r"frontocentral|centro-?parietal|midline|fz|cz|pz|cpz|electrode|roi)\b",
                        folded,
                    )
                )
            else:
                matched = any(
                    term.casefold() in folded for term in self._ASPECT_PATTERNS.get(aspect, ())
                )
            if matched:
                hits.append(aspect)
        return hits

    @staticmethod
    def _requests_cognitive_interpretation(
        query: str,
        entity_matches: Sequence[EntityMatch],
        route: QueryRoute,
    ) -> bool:
        """Detect requests for the functional or cognitive meaning of EEG results."""

        folded = " ".join(query.casefold().split())
        has_eeg_target = any(
            match.entity_type in {
                EntityType.ERP_COMPONENT,
                EntityType.FREQUENCY_BAND,
            }
            for match in entity_matches
        )
        if route is not QueryRoute.SCIENTIFIC_EVIDENCE and not has_eeg_target:
            return False

        patterns = (
            r"(?:什么|哪些|何种).{0,8}(?:认知|心理|神经)?过程",
            r"(?:与|和).{0,12}(?:过程|机制|功能).{0,6}相关",
            r"(?:反映|代表|说明|意味着|表明).{0,10}(?:什么|哪些|何种)?",
            r"(?:认知|心理|神经)(?:过程|机制)",
            r"功能意义|生理意义|如何解释|怎么解释",
            r"\bwhat (?:cognitive |neural |psychological )?process",
            r"\bwhich (?:cognitive |neural |psychological )?process",
            r"\b(?:reflects?|indexes?|indicates?|represents?|means?)\b",
            r"\bfunctional significance\b",
            r"\bcognitive (?:process|mechanism|interpretation)\b",
            r"\bassociated with what\b",
        )
        return any(re.search(pattern, folded, re.IGNORECASE) for pattern in patterns)

    @staticmethod
    def _cognitive_process_terms(
        query: str,
        component_terms: Sequence[str],
        paradigm_terms: Sequence[str],
    ) -> list[str]:
        """Create general, cue-conditioned cognitive-process retrieval terms."""

        folded = " ".join(
            [
                query.casefold(),
                *(term.casefold() for term in component_terms),
                *(term.casefold() for term in paradigm_terms),
            ]
        )
        terms = [
            "cognitive mechanism",
            "functional significance",
            "information processing",
        ]
        families: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
            (
                ("semantic", "语义", "incongruent", "不一致", "n400"),
                (
                    "semantic access",
                    "lexical-semantic retrieval",
                    "semantic integration",
                    "contextual integration",
                    "expectancy violation",
                    "prediction error",
                    "contextual predictability",
                ),
            ),
            (
                ("flanker", "stroop", "conflict", "冲突", "n2", "theta"),
                (
                    "conflict monitoring",
                    "cognitive control",
                    "response inhibition",
                    "attentional control",
                ),
            ),
            (
                ("oddball", "p300", "p3", "n2pc", "alpha", "attention", "注意"),
                (
                    "attention allocation",
                    "target detection",
                    "context updating",
                    "selective attention",
                    "attentional inhibition",
                ),
            ),
            (
                ("ern", "frn", "rewp", "error", "feedback", "错误", "反馈"),
                (
                    "error monitoring",
                    "performance monitoring",
                    "feedback evaluation",
                    "reward prediction error",
                ),
            ),
            (
                ("memory", "working memory", "记忆", "cnv", "lpp"),
                (
                    "working memory",
                    "memory updating",
                    "motivational relevance",
                    "sustained attention",
                ),
            ),
        )
        for cues, process_terms in families:
            if any(cue in folded for cue in cues):
                terms.extend(process_terms)
        return list(dict.fromkeys(terms))

    @staticmethod
    def _condition_terms(query: str) -> list[str]:
        """Return condition-specific English anchors without inventing conditions."""

        folded = " ".join(query.casefold().split())
        terms = ["condition contrast difference effect"]
        families: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
            (
                ("semantic", "语义", "incongruent", "不一致", "n400"),
                (
                    "semantic congruity",
                    "semantic incongruity",
                    "semantically congruent",
                    "semantically incongruent",
                    "semantic violation",
                    "context expectancy",
                ),
            ),
            (
                ("flanker", "stroop", "冲突", "congruent", "incongruent"),
                ("congruent incongruent", "compatible incompatible", "conflict condition"),
            ),
            (
                ("oddball", "target", "standard", "目标", "标准"),
                ("target standard", "rare frequent", "deviant standard"),
            ),
            (
                ("go/no-go", "nogo", "抑制"),
                ("go nogo", "response inhibition", "commission error"),
            ),
            (
                ("semantic_error", "semantic error", "semantic violation", "语义错误"),
                (
                    "semantic violation",
                    "semantic incongruity",
                    "semantic mismatch",
                    "semantically incongruent",
                    "expectancy violation",
                ),
            ),
            (
                ("attribute_error", "attribute error", "属性错误"),
                ("attribute violation", "feature mismatch", "property mismatch"),
            ),
            (
                ("structure_error", "structural error", "结构错误"),
                ("structural violation", "layout inconsistency", "interface layout error"),
            ),
            (
                ("missing_information", "missing information", "信息缺失"),
                ("information omission", "missing element", "incomplete information"),
            ),
        )
        for cues, additions in families:
            if any(cue in folded for cue in cues):
                terms.extend(additions)
        return list(dict.fromkeys(terms))

    @classmethod
    def _has_cognitive_relation_evidence(
        cls,
        text: str,
        target_terms: Sequence[str],
    ) -> bool:
        """Require target + relation + a concrete cognitive process in one window."""

        relation_re = re.compile(
            r"(?:\b(?:reflects?|indexes?|indicates?|represents?|signals?|encodes?)\b|"
            r"\b(?:is|are|was|were)\s+(?:strongly\s+)?(?:associated|related|linked)\s+with\b|"
            r"\b(?:associated|related|linked)\s+with\b|"
            r"\b(?:sensitive|responsive)\s+to\b|"
            r"\b(?:modulated|driven|explained|accounted for)\s+by\b|"
            r"\b(?:interpreted|viewed|regarded|considered|understood)\s+as\b|"
            r"\b(?:thought|believed|proposed|suggested)\s+to\s+(?:reflect|index|indicate|represent)\b|"
            r"\b(?:as\s+)?(?:an?\s+)?(?:index|marker|signature)\s+of\b|"
            r"\b(?:predicts?|correlates?\s+with)\b|"
            r"\b(?:elicits?|produces?|generates?|enhances?|increases?|reduces?|modulates?)\b|"
            r"(?:反映|代表|表征|说明|表明|意味着|指示|标志着|与.{0,10}相关|由.{0,10}驱动|被解释为))",
            re.IGNORECASE,
        )
        process_terms = (
            "semantic access", "semantic retrieval", "lexical-semantic retrieval",
            "semantic processing", "language processing", "information processing",
            "semantic integration", "contextual integration", "expectancy violation",
            "prediction error", "contextual predictability", "conflict monitoring",
            "cognitive control", "response inhibition", "attention allocation",
            "target detection", "context updating", "selective attention",
            "error monitoring", "performance monitoring", "feedback evaluation",
            "reward prediction error", "working memory", "memory updating",
            "motivational relevance", "sustained attention", "语义通达", "语义提取",
            "语义检索", "语义加工", "语言加工", "语义整合", "上下文整合",
            "预期违背", "预测误差", "冲突监控", "认知控制", "反应抑制",
            "注意分配", "目标检测", "情境更新", "错误监控", "反馈评价",
            "工作记忆", "持续注意",
        )
        normalized = " ".join(text.casefold().split())
        windows = [
            part.strip()
            for part in re.split(r"(?<=[.!?。！？;；])\s+|[\n\r]+", normalized)
            if part.strip()
        ]
        if len(windows) > 1:
            windows.extend(
                f"{windows[index]} {windows[index + 1]}"
                for index in range(len(windows) - 1)
                if len(windows[index]) + len(windows[index + 1]) <= 900
            )
        for window in windows or [normalized]:
            target_present = not target_terms or any(
                re.search(
                    rf"(?<![A-Za-z0-9]){re.escape(term.casefold())}(?![A-Za-z0-9])",
                    window,
                )
                for term in target_terms
                if term
            )
            process_present = any(term.casefold() in window for term in process_terms)
            if target_present and process_present and relation_re.search(window):
                return True
        return False

    @staticmethod
    def _prioritize_variants(
        variants: Sequence[QueryVariant],
        aspects: set[QueryAspect],
        max_variants: int,
    ) -> list[QueryVariant]:
        """Guarantee one query per requested aspect before secondary expansions."""

        if max_variants <= 0:
            return []
        priority = (
            QueryAspect.DIRECT_SUPPORT,
            QueryAspect.SINGLE_SUBJECT_LIMITATION,
            QueryAspect.ALTERNATIVE_EXPLANATION,
            QueryAspect.COGNITIVE_INTERPRETATION,
            QueryAspect.PROCEDURE,
            QueryAspect.PARAMETER,
            QueryAspect.DATA_QUALITY,
            QueryAspect.TIME_WINDOW,
            QueryAspect.TOPOGRAPHY,
            QueryAspect.MEASUREMENT,
            QueryAspect.CONDITION,
            QueryAspect.PARADIGM,
            QueryAspect.COMPONENT,
        )
        ordered: list[QueryVariant] = []
        seen_ids: set[int] = set()

        def add(item: QueryVariant) -> None:
            marker = id(item)
            if marker not in seen_ids:
                seen_ids.add(marker)
                ordered.append(item)

        for item in variants:
            if item.source == "original":
                add(item)
                break
        for aspect in priority:
            if aspect not in aspects:
                continue
            candidate = next((item for item in variants if item.aspect is aspect), None)
            if candidate is not None:
                add(candidate)
        for item in variants:
            if item.source == "canonical":
                add(item)
        for item in variants:
            add(item)

        deduped: list[QueryVariant] = []
        seen_text: set[str] = set()
        for item in ordered:
            key = " ".join(item.text.casefold().split())
            if not key or key in seen_text:
                continue
            seen_text.add(key)
            deduped.append(item)
            if len(deduped) >= max_variants:
                break
        return deduped

    def _canonical_terms(self, matches: Sequence[EntityMatch]) -> list[str]:
        return list(dict.fromkeys(match.canonical_name for match in matches))

    def _component_terms(self, matches: Sequence[EntityMatch], query: str) -> list[str]:
        result: list[str] = []
        for match in matches:
            if match.entity_type not in {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}:
                continue
            synonyms = self._ERP_SYNONYMS.get(match.canonical_name, (match.canonical_name,))
            result.extend(synonyms)
        folded = query.casefold()
        for canonical, synonyms in self._ERP_SYNONYMS.items():
            if canonical.casefold() in folded:
                result.extend(synonyms)
        return list(dict.fromkeys(result))

    def _paradigm_terms(
        self,
        matches: Sequence[EntityMatch],
        query: str,
        run_context: RunAnalysisContext | None,
    ) -> list[str]:
        names = [
            match.canonical_name
            for match in matches
            if match.entity_type is EntityType.PARADIGM
        ]
        if run_context and run_context.paradigm:
            names.append(run_context.paradigm)
        if run_context:
            names.extend(run_context.paradigm_aliases)
        folded = query.casefold()
        if any(term in folded for term in (
            "用户界面", "界面", "graphical user interface", "user interface", " hci", " ui"
        )):
            names.append("UI/HCI")
        for canonical in self._PARADIGM_TERMS:
            if canonical.casefold() in folded:
                names.append(canonical)
        result: list[str] = []
        for name in names:
            result.extend(self._PARADIGM_TERMS.get(name, (name,)))
        return list(dict.fromkeys(result))

    @staticmethod
    def _context_terms(run_context: RunAnalysisContext | None) -> list[str]:
        if run_context is None:
            return []
        focused_conditions = run_context.focus_conditions or run_context.conditions
        alias_terms = [
            alias
            for condition in focused_conditions
            for alias in run_context.condition_aliases.get(condition, [])
        ]
        values = [
            run_context.paradigm,
            *run_context.paradigm_aliases,
            *focused_conditions,
            *alias_terms,
            *run_context.focus_components,
            *run_context.focus_frequency_bands,
            *run_context.electrodes_or_rois,
            *run_context.time_windows,
        ]
        for key in ("component", "measurement", "direction"):
            value = run_context.erp_results.get(key)
            if value:
                values.append(str(value))
        return list(dict.fromkeys(str(value).strip() for value in values if value))

    @staticmethod
    def _join(*parts: str) -> str:
        return " ".join(part.strip() for part in parts if part and part.strip())

    @staticmethod
    def _dedupe(variants: Sequence[QueryVariant], limit: int) -> list[QueryVariant]:
        result: list[QueryVariant] = []
        seen: set[str] = set()
        for variant in variants:
            normalized = " ".join(variant.text.split()).casefold()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            result.append(variant.model_copy(update={"text": " ".join(variant.text.split())}))
            if len(result) >= limit:
                break
        return result
