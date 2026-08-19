"""Generic query-time evidence directness policy for EEG literature retrieval.

The policy only changes in-memory ranking. It does not mutate passages,
embeddings, Qdrant, SQLite, assertions, or GraphRAG projections and therefore
never requires an index rebuild.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rag.config import RagSettings
from rag.models import QueryAspect, QueryVariant, SearchCandidate, SourceDocument


@dataclass(frozen=True)
class QueryProfile:
    """Deterministic representation of the answer the user is requesting."""

    target_entities: frozenset[str]
    requested_aspects: frozenset[QueryAspect]
    primary_aspects: frozenset[QueryAspect]
    context_aspects: frozenset[QueryAspect]
    anchor_terms: frozenset[str]
    intent_categories: frozenset[str]
    allows_alternative_entities: bool


class EvidenceDirectnessPolicy:
    """Prefer sources that directly answer the requested scientific aspect."""

    version = "generic-eeg-directness-v7"

    _ENTITY_PATTERNS: dict[str, tuple[str, ...]] = {
        "P100": (r"\bp\s*100\b", r"\bp1\b"),
        "N100": (r"\bn\s*100\b", r"\bn1\b"),
        "P200": (r"\bp\s*200\b", r"\bp2\b"),
        "N200": (r"\bn\s*200\b", r"\bn2\b"),
        "P300": (r"\bp\s*300\b", r"\bp3\b"),
        "P3A": (r"\bp3a\b",),
        "P3B": (r"\bp3b\b",),
        "N400": (r"\bn\s*400\b",),
        "P600": (r"\bp\s*600\b", r"syntactic positive shift", r"late positive component"),
        "LPP": (r"\blpp\b", r"late positive potential"),
        "MMN": (r"\bmmn\b", r"mismatch negativity"),
        "ERN": (r"\bern\b", r"error[- ]related negativity"),
        "FRN": (r"\bfrn\b", r"feedback[- ]related negativity"),
        "REWP": (r"\brewp\b", r"reward positivity"),
        "LRP": (r"\blrp\b", r"lateralized readiness potential"),
        "CNV": (r"\bcnv\b", r"contingent negative variation"),
        "N170": (r"\bn\s*170\b",),
        "N2PC": (r"\bn2pc\b",),
        "THETA": (r"\btheta\b", r"θ", r"\b4\s*[-–]\s*8\s*hz\b"),
        "ALPHA": (r"\balpha\b", r"α", r"\b8\s*[-–]\s*13\s*hz\b"),
        "BETA": (r"\bbeta\b", r"β", r"\b13\s*[-–]\s*30\s*hz\b"),
        "GAMMA": (r"\bgamma\b", r"γ"),
        "DELTA": (r"\bdelta\b", r"δ"),
        "ERP": (r"\berp\b", r"event[- ]related potentials?"),
        "TFR": (r"\btfr\b", r"time[- ]frequency"),
        "ODDBALL": (r"\boddball\b",),
        "FLANKER": (r"\bflanker\b",),
        "STROOP": (r"\bstroop\b",),
        "GO_NOGO": (r"\bgo[/ -]?no[- ]?go\b", r"response inhibition task"),
        "STOP_SIGNAL": (r"\bstop[- ]signal\b",),
        "RESTING_STATE": (r"\bresting[- ]state\b", r"eyes[- ]open", r"eyes[- ]closed"),
        "HCI_UI": (r"human[- ]computer interaction", r"user interface", r"visual interface", r"\bhci\b"),
    }

    _ASPECT_TERMS: dict[QueryAspect, tuple[str, ...]] = {
        QueryAspect.TIME_WINDOW: (
            "time window", "latency", "peak time", "millisecond", "时间窗", "潜伏期", "峰值时间",
        ),
        QueryAspect.TOPOGRAPHY: (
            "topography", "scalp distribution", "electrode", "region", "roi", "头皮分布", "电极", "脑区",
        ),
        QueryAspect.PARADIGM: (
            "paradigm", "task", "oddball", "flanker", "stroop", "go/no-go", "范式", "任务",
        ),
        QueryAspect.CONDITION: (
            "condition", "conditions", "contrast", "contrasts", "congruent",
            "incongruent", "semantic congruity", "semantic incongruity",
            "semantic incongruities", "semantic violation", "semantic violations",
            "semantically congruent", "semantically incongruent", "mismatch",
            "mismatches", "violation", "violations", "semantic conflict",
            "条件", "比较", "对比", "一致", "不一致", "失配", "违反",
            "语义违反", "语义冲突",
        ),
        QueryAspect.MEASUREMENT: (
            "amplitude", "latency", "power", "phase", "connectivity", "coherence",
            "振幅", "波幅", "功率", "相位", "连接",
        ),
        QueryAspect.COGNITIVE_INTERPRETATION: (
            "semantic access", "semantic retrieval", "lexical-semantic retrieval",
            "semantic processing", "language processing", "information processing",
            "semantic integration", "contextual integration", "expectancy violation",
            "prediction error", "contextual predictability", "conflict monitoring",
            "cognitive control", "response inhibition", "attention allocation",
            "target detection", "context updating", "selective attention",
            "error monitoring", "performance monitoring", "feedback evaluation",
            "reward prediction error", "working memory", "memory updating",
            "motivational relevance", "sustained attention", "认知过程", "语义通达",
            "语义提取", "语义检索", "语义加工", "语言加工", "语义整合",
            "上下文整合", "预期违背", "预测误差", "冲突监控", "认知控制",
            "反应抑制", "注意分配", "目标检测", "情境更新", "错误监控",
            "反馈评价", "工作记忆", "持续注意",
        ),
        QueryAspect.PROCEDURE: (
            "procedure", "workflow", "how to", "pipeline", "步骤", "流程", "如何", "怎么",
        ),
        QueryAspect.PARAMETER: (
            "parameter", "setting", "threshold", "cutoff", "baseline", "参数", "设置", "阈值", "截止频率", "基线",
        ),
        QueryAspect.DATA_QUALITY: (
            "data quality", "artifact", "noise", "bad channel", "rejection", "质量", "伪迹", "噪声", "坏导", "剔除",
        ),
        QueryAspect.DIRECT_SUPPORT: (
            "direct evidence", "direct support", "user interface", "human-computer interaction",
            "visual interface", "直接证据", "直接支持", "用户界面",
        ),
        QueryAspect.SINGLE_SUBJECT_LIMITATION: (
            "single subject", "single-subject", "individual level", "reliability",
            "trial count", "sample size", "单被试", "个体水平", "可靠性", "试次数", "样本量",
        ),
        QueryAspect.ALTERNATIVE_EXPLANATION: (
            "alternative explanation", "alternative interpretation", "rather than",
            "contradictory", "替代解释", "其他解释", "矛盾证据",
        ),
    }

    # Aspects whose scientific meaning is tied to the query target (ERP component,
    # frequency band, or paradigm). An off-target paper may mention these concepts,
    # but it must not satisfy coverage for a different requested target.
    _TARGET_BOUND_ASPECTS: frozenset[QueryAspect] = frozenset(
        {
            QueryAspect.COMPONENT,
            QueryAspect.TIME_WINDOW,
            QueryAspect.TOPOGRAPHY,
            QueryAspect.PARADIGM,
            QueryAspect.CONDITION,
            QueryAspect.MEASUREMENT,
            QueryAspect.COGNITIVE_INTERPRETATION,
            QueryAspect.DIRECT_SUPPORT,
            QueryAspect.SINGLE_SUBJECT_LIMITATION,
        }
    )

    _COGNITIVE_RELATION_PATTERNS: tuple[str, ...] = (
        r"\b(?:reflects?|indexes?|indicates?|represents?|signals?|encodes?)\b",
        r"\b(?:is|are|was|were)\s+(?:strongly\s+)?(?:associated|related|linked)\s+with\b",
        r"\b(?:associated|related|linked)\s+with\b",
        r"\b(?:sensitive|responsive)\s+to\b",
        r"\b(?:modulated|driven|explained|accounted for)\s+by\b",
        r"\b(?:interpreted|viewed|regarded|considered|understood)\s+as\b",
        r"\b(?:thought|believed|proposed|suggested)\s+to\s+(?:reflect|index|indicate|represent)\b",
        r"\b(?:as\s+)?(?:an?\s+)?(?:index|marker|signature)\s+of\b",
        r"\b(?:predicts?|correlates?\s+with)\b",
        r"\b(?:elicits?|produces?|generates?|enhances?|increases?|reduces?|modulates?)\b",
        r"(?:反映|代表|表征|说明|表明|意味着|指示|标志着|与.{0,10}相关|由.{0,10}驱动|被解释为)",
    )

    # Source-level condition evidence is intentionally weak: a title or abstract
    # can establish that a paper studies a condition, but it cannot prove that the
    # selected passage directly reports the comparison. Passage-level patterns are
    # stricter and represent strong condition coverage.
    _CONDITION_SOURCE_PATTERNS: tuple[str, ...] = (
        r"\bsemantic\s+violations?\b",
        r"\bsemantic\s+incongruit(?:y|ies)\b",
        r"\bsemantic\s+congruit(?:y|ies)\b",
        r"\bsemantically\s+(?:in)?congruent\b",
        r"\b(?:in)?congruent\b",
        r"\b(?:mis)?match(?:es|ed|ing)?\b",
        r"\bviolat(?:e|es|ed|ing|ion|ions)\b",
        r"\bcondition(?:s)?\b",
        r"\bcontrast(?:s|ed|ing)?\b",
        r"语义(?:不)?一致",
        r"语义(?:违反|失配|冲突)",
        r"条件(?:比较|对比|差异)?",
    )

    _CONDITION_PASSAGE_PATTERNS: tuple[str, ...] = (
        # Explicit two-condition comparison.
        r"\bcongruent\b.{0,140}\bincongruent\b",
        r"\bincongruent\b.{0,140}\bcongruent\b",
        r"\b(?:between|compared\s+with|compared\s+to|versus|vs\.?)\b"
        r".{0,120}\b(?:congruent|incongruent|mismatch|violation)\b",
        r"\b(?:larger|smaller|greater|reduced|enhanced|increased|decreased)\b"
        r".{0,100}\b(?:for|in)\b.{0,100}"
        r"\b(?:than|relative\s+to|compared\s+with|compared\s+to)\b"
        r".{0,100}\b(?:condition|congruent|incongruent|mismatch|violation|target|standard)\b",
        # A selected passage that directly names the manipulated condition.
        r"\bsemantic\s+violations?\b",
        r"\bsemantic\s+incongruit(?:y|ies)\b",
        r"\bsemantically\s+incongruent\b",
        r"\b(?:mismatch|violation)\s+conditions?\b",
        r"(?:一致|匹配).{0,60}(?:不一致|失配|违反)",
        r"(?:不一致|失配|违反).{0,60}(?:一致|匹配)",
        r"语义(?:不一致|违反|失配|冲突)",
    )

    _FOCUS_TERMS: dict[str, tuple[str, ...]] = {
        "limitation": (
            "reliability", "reliable", "single subject", "single-subject", "single participant",
            "individual-level", "test-retest", "sample size", "trial count",
            "disorders of consciousness", "可靠性", "单被试", "单个被试", "个体水平",
            "样本量", "试次数",
        ),
        "method": (
            "guideline", "guidelines", "recommendation", "recommendations", "primer",
            "method", "methods", "methodological", "eliciting", "recording", "quantifying",
            "quantification", "measurement", "preprocessing", "pipeline", "protocol",
            "research standards", "reproducibility", "consistency", "statistical testing",
            "statistical method", "nonparametric", "permutation test", "cluster-based",
            "analysis method", "指南", "建议", "方法", "记录", "诱发", "量化", "测量",
            "预处理", "流程", "规范", "可重复性", "统计检验", "非参数", "置换检验",
        ),
        "tool": (
            "toolbox", "software", "package", "plugin", "open-source toolbox", "工具箱", "软件", "工具",
        ),
        "application": (
            "brain-computer interface", "brain computer interface", "brain-computer interfacing",
            "brain computer interfacing", "bci", "application", "applications",
            "clinical application", "diagnostic", "classification", "communication system",
            "interface control", "brain computer", "脑机接口", "临床应用", "诊断", "分类", "界面控制",
        ),
    }

    _CONTEXT_ASPECTS = frozenset(
        {QueryAspect.COMPONENT, QueryAspect.CONDITION, QueryAspect.PARADIGM}
    )

    _GENERIC_ANCHOR_TERMS = {
        "process", "processing", "mechanism", "information", "meaning", "interpretation",
        "functional significance", "cognitive process", "reflect", "reflects", "index", "indexes",
        "associated", "related", "evidence", "effect", "effects", "study", "studies",
        "过程", "机制", "意义", "解释", "反映", "代表", "相关", "证据", "效应", "研究",
    }

    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self._compiled_entities = {
            name: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
            for name, patterns in self._ENTITY_PATTERNS.items()
        }
        self._cognitive_relation_re = re.compile(
            "(?:" + "|".join(self._COGNITIVE_RELATION_PATTERNS) + ")",
            re.IGNORECASE,
        )
        self._condition_source_re = re.compile(
            "(?:" + "|".join(self._CONDITION_SOURCE_PATTERNS) + ")",
            re.IGNORECASE | re.DOTALL,
        )
        self._condition_passage_re = re.compile(
            "(?:" + "|".join(self._CONDITION_PASSAGE_PATTERNS) + ")",
            re.IGNORECASE | re.DOTALL,
        )

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "enabled": self.settings.directness_rerank_enabled,
            "max_adjustment": self.settings.directness_max_adjustment,
            "target_title_boost": self.settings.directness_target_title_boost,
            "target_abstract_boost": self.settings.directness_target_abstract_boost,
            "query_anchor_boost": self.settings.directness_query_anchor_boost,
            "requested_aspect_boost": self.settings.directness_requested_aspect_boost,
            "primary_focus_boost": self.settings.directness_primary_focus_boost,
            "off_target_entity_penalty": self.settings.directness_off_target_entity_penalty,
            "incidental_mention_penalty": self.settings.directness_incidental_mention_penalty,
            "unrequested_focus_penalty": self.settings.directness_unrequested_focus_penalty,
            "missing_requested_aspect_penalty": self.settings.directness_missing_requested_aspect_penalty,
            "focus_escape_anchor_coverage": self.settings.directness_focus_escape_anchor_coverage,
            "aspect_first_enabled": getattr(self.settings, "directness_aspect_first_enabled", True),
        }

    def apply(
        self,
        query: str,
        candidates: Sequence[SearchCandidate],
        sources: Mapping[str, SourceDocument],
        requested_aspects: Sequence[QueryAspect] = (),
        query_variants: Sequence[QueryVariant] = (),
    ) -> list[SearchCandidate]:
        if not candidates or not self.settings.directness_rerank_enabled:
            return list(candidates)

        profile = self._build_query_profile(query, requested_aspects, query_variants)
        if not profile.target_entities and not profile.requested_aspects and not profile.anchor_terms:
            return list(candidates)

        adjusted: list[SearchCandidate] = []
        for candidate in candidates:
            source = sources.get(candidate.source_id)
            title = source.title if source is not None else ""
            abstract = self._source_abstract(source)
            section = candidate.section_title or ""

            title_folded = self._fold(title)
            abstract_folded = self._fold(abstract)
            passage_folded = self._fold(candidate.text)
            section_folded = self._fold(section)
            title_abstract = " ".join(value for value in (title_folded, abstract_folded) if value)

            title_entities = self._extract_entities(title_folded)
            abstract_entities = self._extract_entities(abstract_folded)
            passage_entities = self._extract_entities(passage_folded)
            source_entities = title_entities | abstract_entities

            title_target_hits = profile.target_entities & title_entities
            abstract_target_hits = profile.target_entities & abstract_entities
            passage_target_hits = profile.target_entities & passage_entities
            off_target_title_entities = title_entities - profile.target_entities

            title_anchor_ratio = self._anchor_coverage(title_folded, profile.anchor_terms)
            abstract_anchor_ratio = self._anchor_coverage(abstract_folded, profile.anchor_terms)
            source_anchor_ratio = max(title_anchor_ratio, abstract_anchor_ratio)

            title_aspect_hits = self._aspect_hits(
                title_folded,
                profile.requested_aspects,
                profile.target_entities,
                evidence_level="source",
            )
            source_aspect_hits = self._aspect_hits(
                title_abstract,
                profile.requested_aspects,
                profile.target_entities,
                evidence_level="source",
            )
            passage_aspect_hits = self._aspect_hits(
                passage_folded,
                profile.requested_aspects,
                profile.target_entities,
                evidence_level="passage",
            )
            # Keep structured non-cognitive hits generated by retrieval, but never
            # trust an old broad cognitive hit unless the relation test above passes.
            metadata_hits = {
                QueryAspect(value)
                for value in candidate.metadata.get("aspect_hits", [])
                if value in QueryAspect._value2member_map_
            }
            metadata_hits.discard(QueryAspect.COGNITIVE_INTERPRETATION)
            metadata_hits.discard(QueryAspect.CONDITION)
            passage_aspect_hits |= metadata_hits

            # Target alignment is stricter than a local target mention. A paper whose
            # title explicitly focuses on another component (for example P3b/P600)
            # cannot satisfy an N400 query merely because N400 appears incidentally
            # in its abstract or selected passage. A neutral/broad title may still
            # align through a direct abstract or passage match.
            off_target_title_focus = bool(
                profile.target_entities
                and off_target_title_entities
                and not title_target_hits
            )
            if not profile.target_entities:
                query_target_match = True
                target_alignment_level = "not_applicable"
            elif title_target_hits:
                query_target_match = True
                target_alignment_level = "title"
            elif not off_target_title_focus and abstract_target_hits:
                query_target_match = True
                target_alignment_level = "abstract"
            elif not off_target_title_focus and passage_target_hits:
                query_target_match = True
                target_alignment_level = "passage"
            elif abstract_target_hits or passage_target_hits:
                query_target_match = False
                target_alignment_level = "incidental"
            else:
                query_target_match = False
                target_alignment_level = "none"

            raw_condition_source_coverage = (
                0.5 if QueryAspect.CONDITION in source_aspect_hits else 0.0
            )
            raw_condition_passage_coverage = (
                1.0 if QueryAspect.CONDITION in passage_aspect_hits else 0.0
            )
            raw_condition_coverage = max(
                raw_condition_source_coverage, raw_condition_passage_coverage
            )

            if query_target_match:
                effective_source_aspect_hits = set(source_aspect_hits)
                effective_passage_aspect_hits = set(passage_aspect_hits)
            else:
                effective_source_aspect_hits = (
                    set(source_aspect_hits) - self._TARGET_BOUND_ASPECTS
                )
                effective_passage_aspect_hits = (
                    set(passage_aspect_hits) - self._TARGET_BOUND_ASPECTS
                )

            condition_source_coverage = (
                raw_condition_source_coverage if query_target_match else 0.0
            )
            condition_passage_coverage = (
                raw_condition_passage_coverage if query_target_match else 0.0
            )
            condition_coverage = max(
                condition_source_coverage, condition_passage_coverage
            )

            all_aspect_hits = source_aspect_hits | passage_aspect_hits
            effective_aspect_hits = (
                effective_source_aspect_hits | effective_passage_aspect_hits
            )
            primary_hits = effective_aspect_hits & profile.primary_aspects
            primary_coverage = (
                len(primary_hits) / len(profile.primary_aspects)
                if profile.primary_aspects
                else 1.0
            )
            requested_hit_count = len(profile.requested_aspects & effective_aspect_hits)

            source_focus, source_focus_origins = self._source_focus_categories(
                title_folded, section_folded, abstract_folded
            )
            unrequested_focus = source_focus - profile.intent_categories

            boosts: list[str] = []
            penalties: list[str] = []
            adjustment = 0.0

            if title_target_hits:
                adjustment += self.settings.directness_target_title_boost
                boosts.append("target_entity_in_title")
            elif abstract_target_hits:
                adjustment += self.settings.directness_target_abstract_boost
                boosts.append("target_entity_in_abstract")

            if source_anchor_ratio > 0:
                adjustment += self.settings.directness_query_anchor_boost * source_anchor_ratio
                boosts.append("query_anchor_match")

            if profile.requested_aspects and requested_hit_count:
                aspect_ratio = requested_hit_count / len(profile.requested_aspects)
                adjustment += self.settings.directness_requested_aspect_boost * aspect_ratio
                boosts.append("requested_aspect_match")

            if (
                not unrequested_focus
                and (title_target_hits or abstract_target_hits or not profile.target_entities)
                and (not profile.primary_aspects or primary_coverage >= 1.0)
            ):
                adjustment += self.settings.directness_primary_focus_boost
                boosts.append("primary_focus_matches_query")

            if (
                profile.target_entities
                and off_target_title_entities
                and not title_target_hits
                and not profile.allows_alternative_entities
            ):
                adjustment -= self.settings.directness_off_target_entity_penalty
                penalties.append("title_focuses_on_other_entity")

            if (
                profile.target_entities
                and passage_target_hits
                and not source_entities.intersection(profile.target_entities)
            ):
                adjustment -= self.settings.directness_incidental_mention_penalty
                penalties.append("target_only_incidental_in_passage")

            # Unrequested reliability/method/tool/application focus is penalized.
            # Escape is deliberately strict: the title itself must directly state
            # every primary answer aspect, not merely contain generic anchor words.
            focus_escape = bool(
                unrequested_focus
                and title_target_hits
                and profile.primary_aspects
                and profile.primary_aspects.issubset(title_aspect_hits)
                and title_anchor_ratio >= self.settings.directness_focus_escape_anchor_coverage
            )
            if unrequested_focus and not focus_escape:
                adjustment -= (
                    self.settings.directness_unrequested_focus_penalty
                    * min(len(unrequested_focus), 2)
                )
                penalties.append(
                    "unrequested_primary_focus:" + ",".join(sorted(unrequested_focus))
                )

            if profile.primary_aspects and primary_coverage < 1.0:
                missing_ratio = 1.0 - primary_coverage
                adjustment -= (
                    self.settings.directness_missing_requested_aspect_penalty
                    * missing_ratio
                )
                missing_names = sorted(
                    aspect.value for aspect in profile.primary_aspects - primary_hits
                )
                penalties.append("missing_requested_aspect:" + ",".join(missing_names))

            limit = self.settings.directness_max_adjustment
            adjustment = max(-limit, min(limit, adjustment))
            base_score = self._base_score(candidate)

            item = candidate.model_copy(deep=True)
            item.rerank_score = base_score + adjustment
            item.metadata = {
                **item.metadata,
                "source_title": title,
                "directness_policy_version": self.version,
                "directness_base_score": base_score,
                "directness_adjustment": adjustment,
                "directness_boosts": boosts,
                "directness_penalties": penalties,
                "directness_target_entities": sorted(profile.target_entities),
                "directness_title_entities": sorted(title_entities),
                "directness_title_aspect_hits": sorted(a.value for a in title_aspect_hits),
                "directness_source_aspect_hits": sorted(a.value for a in source_aspect_hits),
                "directness_passage_aspect_hits": sorted(a.value for a in passage_aspect_hits),
                # Raw relation-validated hits are retained for diagnostics. Public
                # coverage and final selection use only the effective aligned hits.
                "directness_evidence_aspect_hits": sorted(a.value for a in all_aspect_hits),
                "directness_effective_source_aspect_hits": sorted(
                    a.value for a in effective_source_aspect_hits
                ),
                "directness_effective_passage_aspect_hits": sorted(
                    a.value for a in effective_passage_aspect_hits
                ),
                "directness_effective_aspect_hits": sorted(
                    a.value for a in effective_aspect_hits
                ),
                "directness_query_target_match": query_target_match,
                "directness_target_alignment_level": target_alignment_level,
                "directness_title_target_match": bool(title_target_hits),
                "directness_abstract_target_match": bool(abstract_target_hits),
                "directness_passage_target_match": bool(passage_target_hits),
                "directness_off_target_title_focus": off_target_title_focus,
                "directness_off_target_entities": sorted(off_target_title_entities),
                "directness_target_bound_aspects": sorted(
                    aspect.value for aspect in self._TARGET_BOUND_ASPECTS
                ),
                "directness_raw_condition_source_coverage": raw_condition_source_coverage,
                "directness_raw_condition_passage_coverage": raw_condition_passage_coverage,
                "directness_raw_condition_coverage": raw_condition_coverage,
                "directness_condition_source_coverage": condition_source_coverage,
                "directness_condition_passage_coverage": condition_passage_coverage,
                "directness_condition_coverage": condition_coverage,
                "directness_condition_coverage_level": (
                    "passage"
                    if condition_passage_coverage >= 1.0
                    else "source"
                    if condition_source_coverage > 0.0
                    else "none"
                ),
                "directness_primary_requested_aspects": sorted(a.value for a in profile.primary_aspects),
                "directness_context_requested_aspects": sorted(a.value for a in profile.context_aspects),
                "directness_primary_aspect_hits": sorted(a.value for a in primary_hits),
                "directness_primary_aspect_coverage": primary_coverage,
                # Backward-compatible aliases used by service traces/tests.
                "directness_critical_requested_aspects": sorted(a.value for a in profile.primary_aspects),
                "directness_critical_aspect_hits": sorted(a.value for a in primary_hits),
                "directness_critical_aspect_coverage": primary_coverage,
                "directness_query_anchor_coverage": source_anchor_ratio,
                "directness_source_focus": sorted(source_focus),
                "directness_source_focus_origins": source_focus_origins,
                "directness_focus_escape": focus_escape,
            }
            adjusted.append(item)

        return sorted(
            adjusted,
            key=lambda item: (-self._base_score(item), -item.rrf_score, item.passage_id),
        )

    def _build_query_profile(
        self,
        query: str,
        requested_aspects: Sequence[QueryAspect],
        query_variants: Sequence[QueryVariant],
    ) -> QueryProfile:
        query_folded = self._fold(query)
        combined = self._fold(" ".join([query, *(variant.text for variant in query_variants)]))
        target_entities = self._extract_entities(query_folded)
        if not target_entities:
            target_entities = self._extract_entities(combined)
        aspects = frozenset(requested_aspects)
        primary_aspects, context_aspects = self._split_aspects(aspects)
        anchor_terms = self._extract_anchor_terms(
            query, query_variants, target_entities, aspects
        )

        # Intent categories are inferred from the user's wording only. Generated
        # query variants must not accidentally grant a method/application waiver.
        intent_categories: set[str] = set()
        if QueryAspect.SINGLE_SUBJECT_LIMITATION in aspects:
            intent_categories.add("limitation")
        if aspects.intersection(
            {QueryAspect.PROCEDURE, QueryAspect.PARAMETER, QueryAspect.DATA_QUALITY}
        ):
            intent_categories.update({"method", "tool"})
        for category, terms in self._FOCUS_TERMS.items():
            if self._contains_any(query_folded, terms):
                intent_categories.add(category)

        return QueryProfile(
            target_entities=frozenset(target_entities),
            requested_aspects=aspects,
            primary_aspects=primary_aspects,
            context_aspects=context_aspects,
            anchor_terms=frozenset(anchor_terms),
            intent_categories=frozenset(intent_categories),
            allows_alternative_entities=(QueryAspect.ALTERNATIVE_EXPLANATION in aspects),
        )

    def _extract_entities(self, text: str) -> set[str]:
        # Python ``\b`` treats CJK and ASCII letters/digits as word characters,
        # so strings such as ``条件下N400增强`` have no boundary around N400.
        # Insert a search-only separator at CJK/ASCII transitions.
        searchable = re.sub(
            r"(?<=[\u3400-\u9fff])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])(?=[\u3400-\u9fff])",
            " ",
            text,
        )
        entities: set[str] = set()
        for name, patterns in self._compiled_entities.items():
            if any(pattern.search(searchable) for pattern in patterns):
                entities.add(name)
        if entities - {"ERP", "TFR"}:
            entities.discard("ERP")
            entities.discard("TFR")
        return entities

    def _extract_anchor_terms(
        self,
        query: str,
        variants: Sequence[QueryVariant],
        target_entities: set[str],
        requested_aspects: frozenset[QueryAspect],
    ) -> set[str]:
        query_folded = self._fold(query)
        aspect_text: dict[QueryAspect, str] = {}
        for variant in variants:
            if variant.aspect is not None:
                aspect_text[variant.aspect] = " ".join(
                    [aspect_text.get(variant.aspect, ""), self._fold(variant.text)]
                )
        anchors: set[str] = {entity.casefold() for entity in target_entities}
        for aspect in requested_aspects:
            searchable = " ".join([query_folded, aspect_text.get(aspect, "")])
            for term in self._ASPECT_TERMS.get(aspect, ()):
                folded_term = self._fold(term)
                if (
                    folded_term
                    and folded_term not in self._GENERIC_ANCHOR_TERMS
                    and self._term_present(searchable, folded_term)
                ):
                    anchors.add(folded_term)
        return anchors

    def _aspect_hits(
        self,
        text: str,
        requested_aspects: frozenset[QueryAspect],
        target_entities: frozenset[str],
        *,
        evidence_level: str = "passage",
    ) -> set[QueryAspect]:
        hits: set[QueryAspect] = set()
        for aspect in requested_aspects:
            if aspect is QueryAspect.COGNITIVE_INTERPRETATION:
                if self._has_cognitive_relation_evidence(text, target_entities):
                    hits.add(aspect)
            elif aspect is QueryAspect.CONDITION:
                if self._has_condition_evidence(text, evidence_level=evidence_level):
                    hits.add(aspect)
            elif self._contains_any(text, self._ASPECT_TERMS.get(aspect, ())):
                hits.add(aspect)
        return hits

    def _has_condition_evidence(
        self,
        text: str,
        *,
        evidence_level: str,
    ) -> bool:
        """Return condition evidence at the requested granularity.

        ``source`` is a weak document-level signal from title/abstract.
        ``passage`` requires a direct condition phrase or comparison in the
        selected passage and is therefore strong evidence.
        """

        if not text:
            return False
        folded = self._fold(text)
        if evidence_level == "source":
            return self._condition_source_re.search(folded) is not None
        if evidence_level == "passage":
            return self._condition_passage_re.search(folded) is not None
        raise ValueError(f"Unsupported condition evidence level: {evidence_level}")

    def _has_cognitive_relation_evidence(
        self,
        text: str,
        target_entities: frozenset[str],
    ) -> bool:
        if not text:
            return False
        folded = self._fold(text)
        windows = [part.strip() for part in re.split(r"(?<=[.!?。！？;；])\s+|[\n\r]+", folded) if part.strip()]
        if len(windows) > 1:
            windows.extend(
                f"{windows[index]} {windows[index + 1]}"
                for index in range(len(windows) - 1)
                if len(windows[index]) + len(windows[index + 1]) <= 900
            )
        for window in windows or [folded]:
            process_present = self._contains_any(
                window, self._ASPECT_TERMS[QueryAspect.COGNITIVE_INTERPRETATION]
            )
            relation_present = self._cognitive_relation_re.search(window) is not None
            if target_entities:
                target_present = bool(self._extract_entities(window) & set(target_entities))
            else:
                target_present = True
            if target_present and process_present and relation_present:
                return True
        return False

    @classmethod
    def _split_aspects(
        cls,
        requested_aspects: frozenset[QueryAspect],
    ) -> tuple[frozenset[QueryAspect], frozenset[QueryAspect]]:
        primary = frozenset(requested_aspects - cls._CONTEXT_ASPECTS)
        context = frozenset(requested_aspects & cls._CONTEXT_ASPECTS)
        # For a query that asks only about a condition/paradigm, those dimensions
        # are the answer rather than mere context. Component alone is still not a
        # substantive requirement.
        if not primary:
            primary = frozenset(
                aspect for aspect in context if aspect is not QueryAspect.COMPONENT
            )
            context = frozenset(requested_aspects - primary)
        return primary, context

    @classmethod
    def _critical_requested_aspects(
        cls,
        requested_aspects: frozenset[QueryAspect],
    ) -> frozenset[QueryAspect]:
        return cls._split_aspects(requested_aspects)[0]

    def _source_focus_categories(
        self,
        title: str,
        section: str = "",
        abstract: str = "",
    ) -> tuple[set[str], dict[str, list[str]]]:
        categories: set[str] = set()
        origins: dict[str, list[str]] = {}
        for category, terms in self._FOCUS_TERMS.items():
            title_hits = [term for term in terms if self._focus_term_present(title, term)]
            section_hits = [term for term in terms if self._focus_term_present(section, term)]
            abstract_hits = [term for term in terms if self._focus_term_present(abstract, term)]
            matched_origins: list[str] = []
            if title_hits:
                matched_origins.append("title")
            if section_hits:
                matched_origins.append("section")
            if len(set(abstract_hits)) >= 2:
                matched_origins.append("abstract")
            if matched_origins:
                categories.add(category)
                origins[category] = matched_origins
        return categories, origins

    @classmethod
    def _focus_term_present(cls, text: str, term: str) -> bool:
        return cls._term_present(text, term)

    @classmethod
    def _anchor_coverage(cls, text: str, anchors: frozenset[str]) -> float:
        if not text or not anchors:
            return 0.0
        matched = sum(1 for term in anchors if cls._term_present(text, term))
        return min(1.0, matched / len(anchors))

    @staticmethod
    def _base_score(candidate: SearchCandidate) -> float:
        if candidate.rerank_score is not None:
            return float(candidate.rerank_score)
        return float(candidate.rrf_score)

    @staticmethod
    def _fold(value: str) -> str:
        return " ".join(str(value or "").casefold().split())

    @classmethod
    def _contains_any(cls, text: str, terms: Sequence[str]) -> bool:
        return any(cls._term_present(text, term) for term in terms)

    @staticmethod
    def _term_present(text: str, term: str) -> bool:
        if not text or not term:
            return False
        folded_text = str(text).casefold()
        folded_term = str(term).casefold()
        if re.search(r"[a-z0-9]", folded_term):
            return re.search(
                rf"(?<![a-z0-9]){re.escape(folded_term)}(?![a-z0-9])",
                folded_text,
                re.IGNORECASE,
            ) is not None
        return folded_term in folded_text

    @staticmethod
    def _source_abstract(source: SourceDocument | None) -> str:
        if source is None:
            return ""
        metadata = source.metadata or {}
        zotero = metadata.get("zotero_metadata")
        if isinstance(zotero, dict):
            value = zotero.get("abstract_note")
            if value:
                return str(value)
        for key in ("abstract", "abstract_note", "summary"):
            value = metadata.get(key)
            if value:
                return str(value)
        return ""
