"""EEG/ERP-specific, grounded knowledge-graph extraction.

The extractor is intentionally stricter than a generic knowledge-graph extractor:

* evidence must be an exact, continuous substring of the source passage;
* up to three adjacent sentences may form one evidence window;
* time windows, topography, paradigm, conditions, measurement and population are
  normalized into explicit entities and role bindings;
* broad background statements, methods, recommendations and empirical results are
  labelled separately so retrieval can prefer the right evidence context;
* one evidence window may emit several complementary relations, e.g.
  ``OCCURS_WITHIN`` + ``LOCALIZED_TO`` + ``OBSERVED_IN``.

The resulting records are consumed by the LlamaIndex ``PropertyGraphIndex`` KG
transformer.  SQLite remains the audit and citation authority.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag.build.assertion_model_base import AssertionSupplementRequest
from rag.build.assertion_model_local import LocalAssertionModelBackend
from rag.config import RagSettings
from rag.build.extraction_coverage import RuleCoverageAnalyzer, RuleCoverageResult
from rag.models import (
    AssertionBinding,
    AssertionRole,
    Entity,
    EntityMatch,
    EntityMention,
    EntityType,
    ErrorCode,
    EvidenceAssertion,
    Passage,
    RagError,
    ValidationStatus,
)

_DIRECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("increased", re.compile(r"\b(increas(?:e|ed|ing)|larger|higher|enhanced|more positive)\b", re.I)),
    ("decreased", re.compile(r"\b(decreas(?:e|ed|ing)|smaller|lower|reduced|more negative)\b", re.I)),
    ("earlier", re.compile(r"\b(earlier|shorter latency|accelerated)\b", re.I)),
    ("later", re.compile(r"\b(later|longer latency|delayed)\b", re.I)),
    ("stronger", re.compile(r"\b(stronger|greater connectivity|more coherent|larger effect)\b", re.I)),
    ("weaker", re.compile(r"\b(weaker|reduced connectivity|less coherent|smaller effect)\b", re.I)),
    ("positive", re.compile(r"\b(positive association|positively correlated|positive correlation)\b", re.I)),
    ("negative", re.compile(r"\b(negative association|negatively correlated|negative correlation)\b", re.I)),
]
_MEASUREMENT_RE = re.compile(
    r"\b(amplitude|latency|power|connectivity|phase|coherence|slope|area|peak)\b",
    re.IGNORECASE,
)
_TIME_NUMBER = r"-?\d{1,4}(?:\.\d+)?"
_TIME_UNIT = r"ms|msec|milliseconds?|s|sec|seconds?"
_TIME_WINDOW_RE = re.compile(
    rf"(?<!\d)(?:between\s+{_TIME_NUMBER}\s*(?:{_TIME_UNIT})?\s+and\s+"
    rf"{_TIME_NUMBER}\s*(?:{_TIME_UNIT})|"
    rf"from\s+{_TIME_NUMBER}\s*(?:{_TIME_UNIT})?\s+to\s+"
    rf"{_TIME_NUMBER}\s*(?:{_TIME_UNIT})|"
    rf"{_TIME_NUMBER}\s*(?:{_TIME_UNIT})?\s*(?:-|–|—|to)\s*"
    rf"{_TIME_NUMBER}\s*(?:{_TIME_UNIT})|"
    rf"{_TIME_NUMBER}\s*(?:ms|msec|milliseconds?))\b",
    re.I,
)
_TIME_RANGE_PARSE_RE = re.compile(
    rf"^(?:(?:between|from)\s+)?(?P<start>{_TIME_NUMBER})\s*"
    rf"(?P<start_unit>{_TIME_UNIT})?\s*(?:-|–|—|to|and)\s*"
    rf"(?P<end>{_TIME_NUMBER})\s*(?P<end_unit>{_TIME_UNIT})$",
    re.I,
)
_TIME_POINT_PARSE_RE = re.compile(
    rf"^(?P<value>{_TIME_NUMBER})\s*(?P<unit>ms|msec|milliseconds?)$",
    re.I,
)
_AMBIGUOUS_P_ELECTRODES = {"p1", "p2", "p3", "p4"}
_ELECTRODE_CONTEXT_RE = re.compile(
    r"\b(electrodes?|channels?|sites?|leads?|montage|scalp|10[-–]?20|"
    r"sensor(?:s)?)\b|(?:\b(?:at|from|over|on)\s*)$",
    re.I,
)
_ERP_CONTEXT_RE = re.compile(
    r"\b(erp|component|waveform|peak|amplitude|latency|positivity|negativity|"
    r"event-related potential)\b",
    re.I,
)


def _normalize_time_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    folded = unit.casefold()
    return "ms" if folded.startswith("m") else "s"


def _format_time_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _normalize_time_window(value: str) -> str:
    compact = re.sub(r"\s+", " ", value.strip())
    range_match = _TIME_RANGE_PARSE_RE.fullmatch(compact)
    if range_match:
        start = float(range_match.group("start"))
        end = float(range_match.group("end"))
        start_unit = _normalize_time_unit(range_match.group("start_unit"))
        end_unit = _normalize_time_unit(range_match.group("end_unit"))
        unit = end_unit or start_unit or "ms"
        if start_unit and end_unit and start_unit != end_unit:
            if start_unit == "s":
                start *= 1000.0
            if end_unit == "s":
                end *= 1000.0
            unit = "ms"
        return f"{_format_time_number(start)}-{_format_time_number(end)} {unit}"
    point_match = _TIME_POINT_PARSE_RE.fullmatch(compact)
    if point_match:
        return f"{_format_time_number(float(point_match.group('value')))} ms"
    return compact.replace("msec", "ms").replace("milliseconds", "ms")


def _time_range_bounds(value: str) -> tuple[str, str, str] | None:
    normalized = _normalize_time_window(value)
    match = re.fullmatch(
        rf"(?P<start>{_TIME_NUMBER})-(?P<end>{_TIME_NUMBER})\s*(?P<unit>ms|s)",
        normalized,
        re.I,
    )
    if not match:
        return None
    return match.group("start"), match.group("end"), match.group("unit").casefold()
_FREQUENCY_RANGE_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d{1,3}(?:\.\d+)?)\s*Hz\b",
    re.I,
)
_CONDITION_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_ -]{0,30}?)\s+"
    r"(?:versus|vs\.?|compared with|relative to|than)\s+"
    r"([A-Za-z][A-Za-z0-9_ -]{0,30}?)\b",
    re.I,
)
_STAT_RE = re.compile(
    r"\b(p\s*[<=>]\s*0?\.\d+|t\s*\([^)]*\)\s*=\s*-?\d+(?:\.\d+)?|"
    r"F\s*\([^)]*\)\s*=\s*\d+(?:\.\d+)?|CI\s*[:=]?\s*[^.;]+|"
    r"η[p²2]?\s*=\s*\d+(?:\.\d+)?)",
    re.I,
)
_ELECTRODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Fp[12z]?|AF\d+|F(?:p)?[12345678z]|FC[123456z]?|C[123456z]|"
    r"CP[123456z]?|P[12345678z]|PO[3478z]?|O[12z]?|T[345678]|TP[78910]+)(?![A-Za-z0-9])",
    re.I,
)
_TOPOGRAPHY_RE = re.compile(
    r"\b(fronto-?central|centro-?parietal|fronto-?parietal|midline|frontal|central|"
    r"parietal|posterior|occipital|temporal|anterior|left lateralized|right lateralized)\b",
    re.I,
)
_SENTENCE_RE = re.compile(r".+?(?:(?<!\d)[.!?。！？](?=\s|$)|$)", re.S)
_RESULT_CUES = re.compile(
    r"\b(was|were|showed|revealed|found|observed|significant|increased|decreased|"
    r"larger|smaller|maximal|peaked|correlated|predicted|differed)\b",
    re.I,
)
_METHOD_CUES = re.compile(
    r"\b(was measured|were measured|we measured|recorded|filtered|epoched|"
    r"baseline corrected|computed|defined as|analysis window|electrodes were)\b",
    re.I,
)
_RECOMMENDATION_CUES = re.compile(
    r"\b(recommend|should|preferable|best practice|it is advisable|guideline)\b",
    re.I,
)
_LIMITATION_CUES = re.compile(
    r"\b(limit(?:ation|ed)?|caution|cannot|may not|uncertain|should be interpreted)\b",
    re.I,
)
_BACKGROUND_CUES = re.compile(
    r"\b(typically|generally|commonly|is thought to|has been associated|is characterized)\b",
    re.I,
)
_NEGATION_CUES = re.compile(
    r"\b(?:no|not|without|neither|failed to|did not|was not|were not|non[- ]?significant)\b",
    re.I,
)
_HEDGE_CUES = re.compile(
    r"\b(?:may|might|could|possibly|suggest(?:s|ed)?|appears? to|likely|tentative|"
    r"expected|hypothesi[sz]ed|predicted|anticipated)\b",
    re.I,
)
_HYPOTHESIS_CUES = re.compile(
    r"\b(?:we expected|we hypothesi[sz]ed|we predicted|we anticipated|"
    r"the aim of (?:the )?(?:present )?study was to determine whether|"
    r"we sought to determine whether)\b",
    re.I,
)
_TEMPORAL_NON_ANATOMICAL_CUES = re.compile(
    r"\btemporal (?:invariability|stability|sequence|window|course|resolution|dynamics)\b",
    re.I,
)
_ANATOMICAL_CUES = re.compile(
    r"\b(?:cortex|cortical|lobe|gyrus|sulcus|brain region|source localized|"
    r"source localised|neural generator|brodmann|hemisphere)\b",
    re.I,
)
_ELECTRODE_SITE_CUES = re.compile(
    r"\b(?:electrodes?|channels?|sites?|leads?|sensors?|scalp|frontocentral|"
    r"centroparietal|centro-parietal|central electrodes?|parietal electrodes?)\b",
    re.I,
)
_REJECTED_COMPONENT_INTERPRETATION = re.compile(
    r"(?:did not elicit (?:an? )?(?P<c1>[A-Za-z]+\d+)|"
    r"no (?P<c2>[A-Za-z]+\d+) effect (?:was )?observed|"
    r"interpretation .* as (?:an? )?(?P<c3>[A-Za-z]+\d+) appears implausible|"
    r"unlikely to (?:be|reflect) (?:an? )?(?P<c4>[A-Za-z]+\d+))",
    re.I,
)


class _Candidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subject: str
    predicate: str
    object: str
    evidence_text: str
    paradigm: str | None = None
    condition_comparison: str | None = None
    erp_component_or_band: str | None = None
    measurement: str | None = None
    time_window: str | None = None
    electrode_or_roi: str | None = None
    brain_region: str | None = None
    direction: str = "none"
    population: str | None = None
    statistical_context: str | None = None
    cognitive_process: str | None = None
    tool_function: str | None = None
    procedure: str | None = None
    procedure_step: str | None = None
    parameter_setting: str | None = None
    limitations: str | None = None
    claim_context: Literal[
        "result",
        "background",
        "method",
        "recommendation",
        "limitation",
        "hypothesis",
    ] = "result"
    study_design: str | None = None
    modality: Literal["ERP", "EEG", "TFR", "connectivity", "tool", "mixed"] | None = None
    polarity_convention: str | None = None
    evidence_type: str = "literature"
    extraction_confidence: float = Field(default=0.7, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def normalize_model_output(cls, raw: Any) -> Any:
        """Normalize common model field aliases without weakening validation.

        Hosted and local models often return semantically correct fields under
        slightly different names (for example ``relation`` instead of
        ``predicate``).  Normalizing those names before Pydantic validation keeps
        the strict downstream evidence and relation checks intact while avoiding
        purely syntactic rejections.
        """

        if not isinstance(raw, dict):
            return raw

        data = dict(raw)
        aliases = {
            "relation": "predicate",
            "relation_type": "predicate",
            "target": "object",
            "value": "object",
            "evidence": "evidence_text",
            "quote": "evidence_text",
            "source_text": "evidence_text",
            "confidence": "extraction_confidence",
            "component": "erp_component_or_band",
            "component_or_band": "erp_component_or_band",
            "condition": "condition_comparison",
            "electrode": "electrode_or_roi",
            "roi": "electrode_or_roi",
            "statistics": "statistical_context",
        }
        for source_key, target_key in aliases.items():
            if (
                target_key not in data
                and source_key in data
                and data[source_key] is not None
            ):
                data[target_key] = data[source_key]

        claim_context = str(data.get("claim_context") or "result").strip().casefold()
        claim_context_aliases = {
            "results": "result",
            "empirical_result": "result",
            "finding": "result",
            "findings": "result",
            "methods": "method",
            "recommendations": "recommendation",
            "limitations": "limitation",
            "hypotheses": "hypothesis",
            "hypothesis": "hypothesis",
            "prediction": "hypothesis",
        }
        data["claim_context"] = claim_context_aliases.get(
            claim_context,
            claim_context,
        )

        modality = data.get("modality")
        if modality is not None:
            modality_aliases = {
                "erp": "ERP",
                "eeg": "EEG",
                "tfr": "TFR",
                "time-frequency": "TFR",
                "time_frequency": "TFR",
                "connectivity": "connectivity",
                "tool": "tool",
                "mixed": "mixed",
            }
            normalized_modality = str(modality).strip().casefold()
            data["modality"] = modality_aliases.get(
                normalized_modality,
                modality,
            )

        direction = data.get("direction")
        if direction is not None:
            direction_aliases = {
                "increase": "increased",
                "higher": "increased",
                "decrease": "decreased",
                "lower": "decreased",
                "early": "earlier",
                "late": "later",
                "greater": "stronger",
                "smaller": "weaker",
                "no_direction": "none",
                "neutral": "none",
            }
            normalized_direction = str(direction).strip().casefold()
            data["direction"] = direction_aliases.get(
                normalized_direction,
                normalized_direction,
            )

        return data


class AliasRegistry:
    """Canonical EEG term registry plus safe qualifier entity creation."""

    def __init__(self, resource_path: Path | None = None) -> None:
        path = resource_path or Path(__file__).with_name("resources") / "eeg_aliases.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        self.by_type: dict[EntityType, dict[str, list[str]]] = {}
        self.lookup: dict[str, tuple[EntityType, str]] = {}
        for type_name, canonical_map in raw.items():
            entity_type = EntityType(type_name)
            typed: dict[str, list[str]] = {}
            for canonical, aliases in (canonical_map or {}).items():
                alias_list = [str(alias) for alias in aliases or []]
                typed[str(canonical)] = alias_list
                for term in [str(canonical), *alias_list]:
                    self.lookup[term.casefold()] = (entity_type, str(canonical))
            self.by_type[entity_type] = typed
        self._ordered_terms = sorted(self.lookup, key=len, reverse=True)

    def normalize(self, term: str) -> tuple[EntityType, str, float] | None:
        folded = term.strip().casefold()
        if not folded:
            return None
        exact = self.lookup.get(folded)
        if exact:
            return exact[0], exact[1], 1.0
        for alias, (entity_type, canonical) in self.lookup.items():
            if alias in folded or folded in alias:
                return entity_type, canonical, 0.8
        dynamic = self._dynamic_type(term)
        if dynamic is not None:
            return dynamic, self._canonical_dynamic(term, dynamic), 0.9
        return None

    def find_mentions(self, passage: Passage) -> list[Entity]:
        entities: dict[tuple[EntityType, str], Entity] = {}
        occupied: set[tuple[int, int]] = set()
        for folded_term in self._ordered_terms:
            entity_type, canonical = self.lookup[folded_term]
            aliases = [canonical, *self.by_type.get(entity_type, {}).get(canonical, [])]
            for alias in sorted(set(aliases), key=len, reverse=True):
                if re.search(r"[\u3400-\u9fff]", alias):
                    pattern = re.compile(re.escape(alias), re.I)
                else:
                    pattern = re.compile(
                        rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])",
                        re.I,
                    )
                for match in pattern.finditer(passage.text):
                    span = (match.start(), match.end())
                    if any(start <= span[0] and span[1] <= end for start, end in occupied):
                        continue
                    if (
                        entity_type is EntityType.ERP_COMPONENT
                        and match.group(0).casefold() in _AMBIGUOUS_P_ELECTRODES
                        and self._is_electrode_context(
                            passage.text,
                            match.start(),
                            match.end(),
                        )
                    ):
                        # P1/P3 are ERP aliases only outside explicit electrode
                        # contexts. Leaving the span unoccupied lets the dynamic
                        # electrode matcher classify it as ElectrodeOrROI.
                        continue
                    occupied.add(span)
                    self._add_entity_mention(
                        entities,
                        entity_type,
                        canonical,
                        passage.passage_id,
                        match.group(0),
                        match.start(),
                        match.end(),
                        aliases=self.by_type.get(entity_type, {}).get(canonical, []),
                        confidence=1.0,
                    )
        self._add_dynamic_mentions(passage, entities, occupied)
        return sorted(entities.values(), key=lambda item: (item.entity_type.value, item.canonical_name))

    def query_matches(self, query: str) -> list[EntityMatch]:
        pseudo = Passage(
            passage_id="query",
            source_id="query",
            passage_type="body",
            text=query,
            char_start=0,
            char_end=len(query),
            token_count=max(1, len(query.split())),
            content_hash=hashlib.sha256(query.encode()).hexdigest(),
        )
        return [
            EntityMatch(
                entity_id=entity.entity_id,
                entity_type=entity.entity_type,
                canonical_name=entity.canonical_name,
                matched_text=mention.text,
                source="query",
                confidence=entity.normalization_confidence,
            )
            for entity in self.find_mentions(pseudo)
            for mention in entity.source_mentions
        ]

    def expand_query(self, query: str) -> str:
        additions = {
            match.canonical_name
            for match in self.query_matches(query)
            if match.canonical_name.casefold() not in query.casefold()
        }
        return " ".join([query.strip(), *sorted(additions)]).strip()

    def ensure_entity(
        self,
        passage: Passage,
        entities: list[Entity],
        value: str | None,
        entity_type: EntityType,
        *,
        confidence: float = 0.9,
    ) -> Entity | None:
        value = (value or "").strip()
        if not value:
            return None
        normalized = self.normalize(value)
        canonical = normalized[1] if normalized and normalized[0] is entity_type else self._canonical_dynamic(value, entity_type)
        entity_id = self.entity_id(entity_type, canonical)
        existing = next((item for item in entities if item.entity_id == entity_id), None)
        spans = list(re.finditer(re.escape(value), passage.text, re.I))
        if not spans and canonical.casefold() != value.casefold():
            spans = list(re.finditer(re.escape(canonical), passage.text, re.I))
        mentions = [
            EntityMention(
                passage_id=passage.passage_id,
                text=match.group(0),
                char_start=match.start(),
                char_end=match.end(),
            )
            for match in spans
        ]
        if existing:
            known = {(item.char_start, item.char_end) for item in existing.source_mentions}
            existing.source_mentions.extend(
                item for item in mentions if (item.char_start, item.char_end) not in known
            )
            return existing
        entity = Entity(
            entity_id=entity_id,
            entity_type=entity_type,
            canonical_name=canonical,
            aliases=[] if canonical.casefold() == value.casefold() else [value],
            source_mentions=mentions,
            normalization_confidence=confidence,
        )
        entities.append(entity)
        return entity

    @staticmethod
    def entity_id(entity_type: EntityType, canonical: str) -> str:
        material = f"{entity_type.value}:{canonical.casefold()}"
        return f"ent_{hashlib.sha256(material.encode()).hexdigest()[:24]}"

    @staticmethod
    def _canonical_dynamic(value: str, entity_type: EntityType) -> str:
        compact = re.sub(r"\s+", " ", value.strip())
        if entity_type is EntityType.TIME_WINDOW:
            return _normalize_time_window(compact)
        return compact

    @staticmethod
    def _is_electrode_context(text: str, start: int, end: int) -> bool:
        token = text[start:end].casefold()
        if token not in _AMBIGUOUS_P_ELECTRODES:
            return False
        left = text[max(0, start - 64) : start]
        right = text[end : min(len(text), end + 64)]
        local = f"{left} {right}"
        if _ELECTRODE_CONTEXT_RE.search(left) or _ELECTRODE_CONTEXT_RE.search(local):
            return True
        if re.search(r"[,/]\s*(?:P[1-4])\b", right, re.I) or re.search(
            r"\b(?:P[1-4])\s*[,/]\s*$", left, re.I
        ):
            return "electrode" in local.casefold() or "channel" in local.casefold()
        return not _ERP_CONTEXT_RE.search(local) and bool(
            re.search(r"(?:\bat|\bfrom|\bover|\bon)\s*$", left, re.I)
        )

    @staticmethod
    def _dynamic_type(value: str) -> EntityType | None:
        if _TIME_WINDOW_RE.search(value):
            return EntityType.TIME_WINDOW
        if _FREQUENCY_RANGE_RE.search(value):
            return EntityType.FREQUENCY_BAND
        if _ELECTRODE_RE.fullmatch(value.strip()):
            return EntityType.ELECTRODE_OR_ROI
        if _TOPOGRAPHY_RE.fullmatch(value.strip()):
            return EntityType.BRAIN_REGION
        return None

    def _add_dynamic_mentions(
        self,
        passage: Passage,
        entities: dict[tuple[EntityType, str], Entity],
        occupied: set[tuple[int, int]],
    ) -> None:
        patterns: list[tuple[EntityType, re.Pattern[str]]] = [
            (EntityType.TIME_WINDOW, _TIME_WINDOW_RE),
            (EntityType.FREQUENCY_BAND, _FREQUENCY_RANGE_RE),
            (EntityType.ELECTRODE_OR_ROI, _ELECTRODE_RE),
            (EntityType.BRAIN_REGION, _TOPOGRAPHY_RE),
        ]
        for entity_type, pattern in patterns:
            for match in pattern.finditer(passage.text):
                span = (match.start(), match.end())
                if span in occupied:
                    continue
                occupied.add(span)
                text = match.group(0)
                canonical = self._canonical_dynamic(text, entity_type)
                self._add_entity_mention(
                    entities,
                    entity_type,
                    canonical,
                    passage.passage_id,
                    text,
                    match.start(),
                    match.end(),
                    confidence=0.9,
                )

    def _add_entity_mention(
        self,
        entities: dict[tuple[EntityType, str], Entity],
        entity_type: EntityType,
        canonical: str,
        passage_id: str,
        text: str,
        start: int,
        end: int,
        *,
        aliases: Sequence[str] = (),
        confidence: float,
    ) -> None:
        key = (entity_type, canonical)
        mention = EntityMention(
            passage_id=passage_id,
            text=text,
            char_start=start,
            char_end=end,
        )
        existing = entities.get(key)
        if existing:
            existing.source_mentions.append(mention)
        else:
            entities[key] = Entity(
                entity_id=self.entity_id(entity_type, canonical),
                entity_type=entity_type,
                canonical_name=canonical,
                aliases=list(aliases),
                source_mentions=[mention],
                normalization_confidence=confidence,
            )


class AssertionExtractor:
    """Fast, grounded EEG/ERP assertion extraction with optional batched LLM enrichment.

    ``rule_only`` performs deterministic extraction for every passage. ``hybrid_fast``
    performs the same rule pass first, ranks passages by domain information density,
    and sends only high-value passages to the model in bounded batches. ``full_llm``
    sends every uncached passage to the model, still using batching and concurrency at
    the service layer. All model output is validated against the original passage.
    """

    def __init__(self, settings: RagSettings, aliases: AliasRegistry | None = None) -> None:
        self.settings = settings
        self.aliases = aliases or AliasRegistry()
        path = Path(__file__).with_name("resources") / "assertion_templates.yaml"
        self.templates: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        self.max_window_sentences = int(getattr(settings, "extraction_sentence_window", 3))
        self.max_assertions_per_passage = int(
            getattr(settings, "extraction_max_assertions_per_passage", 12)
        )
        self.coverage_analyzer = RuleCoverageAnalyzer()
        self.assertion_backend = LocalAssertionModelBackend(settings)
        # Compatibility injection point used by existing tests/deployments.
        self._client: Any | None = None

    async def close(self) -> None:
        """Close the shared extraction HTTP connection pool."""

        await self.assertion_backend.close()
        self._client = None

    async def extract(
        self,
        passage: Passage,
        entities: list[Entity] | None = None,
    ) -> tuple[list[EvidenceAssertion], list[dict[str, Any]]]:
        """Extract one passage while honoring the configured extraction mode.

        Build uses :meth:`extract_rules` and :meth:`extract_model_batch` directly so
        multiple passages can share one request. This single-passage method remains the
        stable API for tests and callers outside the build pipeline.
        """

        passage_entities = entities if entities is not None else self.aliases.find_mentions(passage)
        rule_assertions, rule_rejected = self.extract_rules(passage, passage_entities)
        mode = self.settings.extraction_mode
        if mode == "rule_only" or not self.settings.assertion_model_configured:
            return rule_assertions, rule_rejected
        priority, _ = self.priority_score(passage, passage_entities, rule_assertions)
        if mode == "hybrid_fast" and priority < self.settings.extraction_priority_threshold:
            return rule_assertions, rule_rejected
        try:
            model_results = await self.extract_model_batch(
                [(passage, passage_entities, rule_assertions)]
            )
        except RagError:
            if not self.settings.allow_rule_extraction_fallback:
                raise
            return rule_assertions, rule_rejected
        model_assertions, model_rejected = model_results.get(passage.passage_id, ([], []))
        return (
            self.merge_assertions(rule_assertions, model_assertions),
            [*rule_rejected, *model_rejected],
        )

    def extract_rules(
        self,
        passage: Passage,
        entities: list[Entity] | None = None,
    ) -> tuple[list[EvidenceAssertion], list[dict[str, Any]]]:
        """Run deterministic multi-sentence extraction without external API calls."""

        passage_entities = entities if entities is not None else self.aliases.find_mentions(passage)
        return self._validate_candidates(
            self._rule_candidates(passage, passage_entities),
            passage,
            passage_entities,
            extraction_model="multi-sentence-rule-extractor",
            extraction_method="rule",
            rule_version="rules-v3",
        )

    async def extract_model_batch(
        self,
        items: Sequence[tuple[Passage, list[Entity], list[EvidenceAssertion]]],
    ) -> dict[str, tuple[list[EvidenceAssertion], list[dict[str, Any]]]]:
        """Enhance several passages in one model call and validate each independently."""

        if not items:
            return {}
        raw_by_passage = await self._model_candidates_batch(items)
        results: dict[str, tuple[list[EvidenceAssertion], list[dict[str, Any]]]] = {}
        for passage, entities, rule_assertions in items:
            coverage = self.coverage_analyzer.analyze(passage, entities, rule_assertions)
            results[passage.passage_id] = self._validate_candidates(
                raw_by_passage.get(passage.passage_id, []),
                passage,
                entities,
                extraction_model=self.settings.extraction_model,
                extraction_method="local_model",
                prompt_version="assertion-v5",
                supplement_reason=",".join(coverage.supplement_reasons) or None,
            )
        return results

    def coverage_result(
        self,
        passage: Passage,
        entities: Sequence[Entity],
        rule_assertions: Sequence[EvidenceAssertion],
    ) -> RuleCoverageResult:
        return self.coverage_analyzer.analyze(passage, entities, rule_assertions)

    def priority_score(
        self,
        passage: Passage,
        entities: Sequence[Entity],
        rule_assertions: Sequence[EvidenceAssertion],
    ) -> tuple[float, list[str]]:
        """Return a deterministic 0..1 priority for LLM enrichment.

        The score favors passages containing EEG components/bands plus literal
        qualifiers that users commonly query. References, boilerplate and very short
        fragments are filtered before any remote request.
        """

        text = passage.text
        folded = text.casefold()
        section = " ".join([*(passage.section_path or []), passage.section_title or ""]).casefold()
        reasons: list[str] = []
        if len(text.strip()) < self.settings.extraction_min_text_chars:
            return 0.0, ["text_too_short"]
        if self.settings.extraction_skip_reference_sections and re.search(
            r"\b(references|bibliography|参考文献|acknowledg(?:e)?ments?)\b", section
        ):
            return 0.0, ["reference_or_boilerplate_section"]
        if re.search(
            r"\b(downloaded from|all rights reserved|copyright|doi:\s*10\.|references)\b",
            folded,
        ) and len(text) < 500:
            return 0.0, ["boilerplate"]

        entity_types = {item.entity_type for item in entities}
        score = 0.0
        if entity_types & {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}:
            score += 0.30
            reasons.append("component_or_band")
        if EntityType.TOOL_FUNCTION in entity_types:
            score += 0.28
            reasons.append("tool_function")
        if EntityType.TIME_WINDOW in entity_types or _TIME_WINDOW_RE.search(text):
            score += 0.12
            reasons.append("time_window")
        if entity_types & {EntityType.ELECTRODE_OR_ROI, EntityType.BRAIN_REGION} or _TOPOGRAPHY_RE.search(text):
            score += 0.12
            reasons.append("topography")
        if EntityType.PARADIGM in entity_types:
            score += 0.10
            reasons.append("paradigm")
        if EntityType.CONDITION in entity_types or _CONDITION_RE.search(text):
            score += 0.08
            reasons.append("condition")
        if EntityType.MEASUREMENT in entity_types or _MEASUREMENT_RE.search(text):
            score += 0.08
            reasons.append("measurement")
        if entity_types & {EntityType.COGNITIVE_PROCESS, EntityType.STATISTICAL_METHOD}:
            score += 0.08
            reasons.append("interpretation_or_statistics")
        if _RESULT_CUES.search(text) or _METHOD_CUES.search(text) or _RECOMMENDATION_CUES.search(text):
            score += 0.08
            reasons.append("relation_cue")
        if passage.passage_type.value in {"tool_reference", "method_note", "table"}:
            score += 0.08
            reasons.append("structured_passage")
        coverage = self.coverage_analyzer.analyze(passage, entities, rule_assertions)
        if not rule_assertions:
            score += 0.16
            reasons.append("rule_gap")
        if not coverage.sufficient:
            score += coverage.priority_score
            reasons.append("coverage_incomplete")
            reasons.extend(coverage.supplement_reasons)
        elif rule_assertions:
            score -= 0.08
            reasons.append("rule_coverage_complete")
        return min(1.0, max(0.0, score)), reasons

    @staticmethod
    def merge_assertions(
        rule_assertions: Sequence[EvidenceAssertion],
        model_assertions: Sequence[EvidenceAssertion],
    ) -> list[EvidenceAssertion]:
        """Merge rule and model output, preferring the richer grounded assertion."""

        merged: dict[tuple[str, ...], EvidenceAssertion] = {}
        for assertion in [*rule_assertions, *model_assertions]:
            key = AssertionExtractor._semantic_key(assertion)
            previous = merged.get(key)
            if previous is None or AssertionExtractor._assertion_quality(
                assertion
            ) > AssertionExtractor._assertion_quality(previous):
                merged[key] = assertion
        return sorted(
            merged.values(),
            key=lambda item: (
                item.evidence_char_start,
                -item.extraction_confidence,
                item.assertion_id,
            ),
        )

    @staticmethod
    def model_contribution_counts(
        rule_assertions: Sequence[EvidenceAssertion],
        model_assertions: Sequence[EvidenceAssertion],
    ) -> tuple[int, int]:
        """Return ``(new_semantic_assertions, overlaps_with_rules)`` for model output."""

        rule_keys = {
            AssertionExtractor._semantic_key(assertion)
            for assertion in rule_assertions
        }
        model_keys = {
            AssertionExtractor._semantic_key(assertion)
            for assertion in model_assertions
        }
        return len(model_keys - rule_keys), len(model_keys & rule_keys)

    def _validate_candidates(
        self,
        raw: Sequence[dict[str, Any]],
        passage: Passage,
        entities: list[Entity],
        *,
        extraction_model: str,
        extraction_method: Literal["rule", "local_model"] = "rule",
        rule_version: str | None = None,
        prompt_version: str | None = None,
        supplement_reason: str | None = None,
    ) -> tuple[list[EvidenceAssertion], list[dict[str, Any]]]:
        accepted_by_key: dict[
            tuple[str, ...],
            tuple[EvidenceAssertion, dict[str, Any]],
        ] = {}
        rejected: list[dict[str, Any]] = []
        for item in raw[: self.max_assertions_per_passage * 3]:
            try:
                candidate = _Candidate.model_validate(item).model_dump(mode="python")
                assertion = self._validate_candidate(
                    candidate,
                    passage,
                    entities,
                    extraction_model=extraction_model,
                    extraction_method=extraction_method,
                    rule_version=rule_version,
                    prompt_version=prompt_version,
                    supplement_reason=supplement_reason,
                )
                key = self._semantic_key(assertion)
                previous = accepted_by_key.get(key)
                if previous is None:
                    accepted_by_key[key] = (assertion, item)
                    continue
                previous_assertion, previous_item = previous
                if self._assertion_quality(assertion) > self._assertion_quality(
                    previous_assertion
                ):
                    rejected.append(
                        {
                            "candidate": previous_item,
                            "reason": "duplicate semantic assertion superseded by a higher-quality candidate",
                            "reason_code": "duplicate_semantic",
                        }
                    )
                    accepted_by_key[key] = (assertion, item)
                else:
                    rejected.append(
                        {
                            "candidate": item,
                            "reason": "duplicate semantic assertion",
                            "reason_code": "duplicate_semantic",
                        }
                    )
            except (RagError, ValidationError, ValueError, TypeError) as exc:
                rejection: dict[str, Any] = {
                    "candidate": item,
                    "reason": str(exc)[:1000],
                    "reason_code": self._rejection_reason_code(exc),
                }
                if isinstance(exc, ValidationError):
                    rejection["schema_errors"] = exc.errors(
                        include_url=False,
                        include_input=False,
                    )
                rejected.append(rejection)
        accepted = sorted(
            (item[0] for item in accepted_by_key.values()),
            key=lambda item: (
                item.evidence_char_start,
                -item.extraction_confidence,
                item.assertion_id,
            ),
        )
        if len(accepted) > self.max_assertions_per_passage:
            for assertion in accepted[self.max_assertions_per_passage :]:
                rejected.append(
                    {
                        "candidate": assertion.model_dump(mode="json"),
                        "reason": "maximum assertions per passage exceeded",
                        "reason_code": "passage_assertion_limit",
                    }
                )
        return accepted[: self.max_assertions_per_passage], rejected

    @staticmethod
    def _rejection_reason_code(exc: Exception) -> str:
        """Convert validation failures into stable, aggregateable reason codes."""

        if isinstance(exc, ValidationError):
            return "candidate_schema_invalid"
        message = str(exc).casefold()
        reason_patterns = (
            ("core fields are incomplete", "core_fields_incomplete"),
            ("exact continuous passage substring", "evidence_not_exact"),
            ("unsupported predicate", "predicate_unsupported"),
            ("missing required qualifier", "required_qualifier_missing"),
            ("required eeg qualifier is missing", "required_eeg_qualifier_missing"),
            ("direction conflicts", "direction_invalid"),
            ("confidence is below threshold", "confidence_below_threshold"),
            ("cannot become a positive difference", "negation_conflict"),
            ("statistical context is not literal", "statistics_not_literal"),
            ("scalp topography cannot be promoted", "anatomy_inference"),
            ("temporal qualifier describes time", "temporal_not_anatomy"),
            ("component interpretation is explicitly rejected", "component_interpretation_rejected"),
            ("spatial qualifier is not literal", "spatial_qualifier_not_literal"),
            ("no normalized eeg entity", "normalized_entity_missing"),
            ("required assertion role binding is missing", "required_role_missing"),
            ("required alternative assertion role is missing", "alternative_role_missing"),
            ("no valid role binding", "role_binding_missing"),
        )
        for fragment, code in reason_patterns:
            if fragment in message:
                return code
        return "validation_other"

    @staticmethod
    def _locate_evidence_span(passage_text: str, evidence_text: str) -> tuple[int, int, str]:
        """Locate evidence conservatively, tolerating whitespace-only normalization.

        The model is still forbidden from paraphrasing. The fallback only repairs
        differences such as a PDF line break becoming a space or multiple spaces
        being collapsed by the model. The returned quote is always sliced verbatim
        from the original passage.
        """

        start = passage_text.find(evidence_text)
        if start >= 0:
            return start, start + len(evidence_text), evidence_text

        normalized_quote = " ".join(evidence_text.split())
        if not normalized_quote:
            return -1, -1, evidence_text

        normalized_chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        for index, char in enumerate(passage_text):
            if char.isspace():
                if not normalized_chars or normalized_chars[-1] == " ":
                    if normalized_chars and normalized_chars[-1] == " ":
                        ends[-1] = index + 1
                    continue
                normalized_chars.append(" ")
                starts.append(index)
                ends.append(index + 1)
                continue
            normalized_chars.append(char)
            starts.append(index)
            ends.append(index + 1)

        normalized_passage = "".join(normalized_chars)
        normalized_start = normalized_passage.find(normalized_quote)
        if normalized_start < 0:
            return -1, -1, evidence_text
        normalized_end = normalized_start + len(normalized_quote)
        original_start = starts[normalized_start]
        original_end = ends[normalized_end - 1]
        return original_start, original_end, passage_text[original_start:original_end]

    @staticmethod
    def _semantic_key(assertion: EvidenceAssertion) -> tuple[str, ...]:
        def normalized(value: str | None) -> str:
            return " ".join((value or "").split()).casefold()

        return (
            assertion.passage_id,
            normalized(assertion.subject),
            normalized(assertion.predicate),
            normalized(assertion.object),
            normalized(assertion.time_window),
            normalized(assertion.erp_component_or_band),
            normalized(assertion.measurement),
            normalized(assertion.electrode_or_roi),
            normalized(assertion.paradigm),
            normalized(assertion.condition_comparison),
            normalized(assertion.direction),
            normalized(assertion.population),
            normalized(assertion.statistical_context),
            str(assertion.negated),
            normalized(assertion.claim_context),
        )

    @staticmethod
    def _assertion_quality(assertion: EvidenceAssertion) -> tuple[int, float, int]:
        qualifier_count = sum(
            value is not None and value != ""
            for value in (
                assertion.paradigm,
                assertion.condition_comparison,
                assertion.measurement,
                assertion.time_window,
                assertion.electrode_or_roi,
                assertion.population,
                assertion.statistical_context,
            )
        )
        return qualifier_count, assertion.extraction_confidence, -len(assertion.evidence_text)

    async def _model_candidates_batch(
        self,
        items: Sequence[tuple[Passage, list[Entity], list[EvidenceAssertion]]],
    ) -> dict[str, list[dict[str, Any]]]:
        requests: list[AssertionSupplementRequest] = []
        for passage, entities, rule_assertions in items:
            coverage = self.coverage_analyzer.analyze(passage, entities, rule_assertions)
            requests.append(
                AssertionSupplementRequest(
                    passage_id=passage.passage_id,
                    passage_text=passage.text,
                    known_entities=[entity.model_dump(mode="json") for entity in entities],
                    rule_assertions=[
                        {
                            "subject": assertion.subject,
                            "predicate": assertion.predicate,
                            "object": assertion.object,
                            "evidence_text": assertion.evidence_text,
                        }
                        for assertion in rule_assertions
                    ],
                    missing_predicates=coverage.missing_predicates,
                    supplement_reasons=coverage.supplement_reasons,
                )
            )
        if self._client is not None:
            self.assertion_backend._client = self._client  # noqa: SLF001
        return await self.assertion_backend.extract_batch(requests)

    def _rule_candidates(self, passage: Passage, entities: list[Entity]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        windows = self._sentence_windows(passage.text, self.max_window_sentences)
        for start, end, evidence in windows:
            nearby = [
                entity
                for entity in entities
                if any(
                    mention.char_start < end and mention.char_end > start
                    for mention in entity.source_mentions
                )
            ]
            eeg_entities = [
                item
                for item in nearby
                if item.entity_type in {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}
            ]
            if not eeg_entities:
                continue
            subject = eeg_entities[0].canonical_name
            measurement_match = _MEASUREMENT_RE.search(evidence)
            direction = next((name for name, pattern in _DIRECTION_PATTERNS if pattern.search(evidence)), "none")
            time_match = _TIME_WINDOW_RE.search(evidence)
            frequency_match = _FREQUENCY_RANGE_RE.search(evidence)
            comparison_cue = re.search(
                r"\b(?:versus|vs\.?|compared with|relative to|than)\b",
                evidence,
                re.I,
            )
            condition_entities = [
                item for item in nearby if item.entity_type is EntityType.CONDITION
            ]
            electrode_values = [item.canonical_name for item in nearby if item.entity_type is EntityType.ELECTRODE_OR_ROI]
            brain_values = [item.canonical_name for item in nearby if item.entity_type is EntityType.BRAIN_REGION]
            paradigm = self._first_entity(nearby, EntityType.PARADIGM)
            population = self._first_entity(nearby, EntityType.POPULATION)
            cognitive = self._first_entity(nearby, EntityType.COGNITIVE_PROCESS)
            stat_match = _STAT_RE.search(evidence)
            measurement = measurement_match.group(1).lower() if measurement_match else None
            time_window = _normalize_time_window(time_match.group(0)) if time_match else None
            if not time_window and frequency_match and eeg_entities[0].entity_type is EntityType.FREQUENCY_BAND:
                time_window = None
            electrode = ", ".join(dict.fromkeys(electrode_values)) or None
            brain = ", ".join(dict.fromkeys(brain_values)) or None
            condition_names: list[str] = []
            for entity in sorted(
                condition_entities,
                key=lambda item: min(
                    (mention.char_start for mention in item.source_mentions),
                    default=10**9,
                ),
            ):
                if entity.canonical_name not in condition_names:
                    condition_names.append(entity.canonical_name)
            condition = (
                f"{condition_names[0]} vs {condition_names[1]}"
                if comparison_cue and len(condition_names) >= 2
                else None
            )
            context = self._claim_context(evidence)
            base = {
                "subject": subject,
                "evidence_text": evidence,
                "paradigm": paradigm,
                "condition_comparison": condition,
                "erp_component_or_band": subject,
                "measurement": measurement,
                "time_window": time_window,
                "electrode_or_roi": electrode,
                "brain_region": brain,
                "direction": direction,
                "population": population,
                "statistical_context": stat_match.group(0) if stat_match else None,
                "cognitive_process": cognitive,
                "claim_context": context,
                "modality": self._modality(eeg_entities, evidence),
                "extraction_confidence": self._rule_confidence(
                    context=context,
                    has_stat=bool(stat_match),
                    has_time=bool(time_window),
                    has_topography=bool(electrode or brain),
                    has_paradigm=bool(paradigm),
                ),
            }
            if time_window:
                candidates.append({**base, "predicate": "occurs_within", "object": time_window, "direction": "none"})
            if electrode or brain:
                candidates.append({**base, "predicate": "localized_to", "object": electrode or brain or "topography", "direction": "none"})
            if paradigm:
                candidates.append({**base, "predicate": "observed_in", "object": paradigm})
            if condition and (measurement or direction != "none"):
                candidates.append({**base, "predicate": "differs_between", "object": condition})
            elif measurement and (direction != "none" or cognitive):
                candidates.append({**base, "predicate": "associated_with", "object": measurement})
        return candidates

    def _normalize_candidate_semantics(
        self,
        candidate: dict[str, Any],
        evidence_text: str,
    ) -> None:
        """Apply conservative semantic guards before relation validation.

        The function only normalizes information that is literal in the quote. It
        rejects known false-positive patterns instead of allowing them to become
        graph edges.
        """

        context = self._claim_context(evidence_text)
        if context == "hypothesis":
            candidate["claim_context"] = "hypothesis"

        predicate = str(candidate.get("predicate") or "").strip()
        subject = str(candidate.get("subject") or "").strip()
        component = str(
            candidate.get("erp_component_or_band") or subject
        ).strip()

        # Preserve complete ranges. Model/rule output occasionally collapses
        # "250-400 ms" to one boundary, which creates duplicate and misleading
        # occurs_within assertions.
        time_match = _TIME_WINDOW_RE.search(evidence_text)
        if predicate == "occurs_within" and time_match:
            normalized_time = _normalize_time_window(time_match.group(0))
            candidate["time_window"] = normalized_time
            candidate["object"] = normalized_time

        rejected_components = {
            value.casefold()
            for match in _REJECTED_COMPONENT_INTERPRETATION.finditer(evidence_text)
            for value in match.groupdict().values()
            if value
        }
        if (
            component.casefold() in rejected_components
            and predicate
            in {
                "occurs_within",
                "localized_to",
                "observed_in",
                "differs_between",
                "associated_with",
                "reflects",
                "predicts",
            }
        ):
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "component interpretation is explicitly rejected by the source",
            )

        if predicate != "localized_to":
            return

        object_value = str(candidate.get("object") or "").strip()
        brain_region = str(candidate.get("brain_region") or "").strip()
        spatial_value = brain_region or object_value
        if (
            _TEMPORAL_NON_ANATOMICAL_CUES.search(evidence_text)
            and "temporal" in spatial_value.casefold()
        ):
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "temporal qualifier describes time, not a brain region",
            )

        # Electrode/scalp distributions are observation sites, not cortical source
        # localization. Normalize the predicate rather than inventing anatomy.
        if _ELECTRODE_SITE_CUES.search(evidence_text) and not _ANATOMICAL_CUES.search(
            evidence_text
        ):
            candidate["predicate"] = "observed_over"
            candidate["brain_region"] = None
            if not candidate.get("electrode_or_roi"):
                literal_site = re.search(
                    r"\b(?:nine\s+)?(?:frontocentral|centro-?parietal|central|"
                    r"parietal|frontal|occipital)?\s*(?:electrodes?|channels?|sites?)\b",
                    evidence_text,
                    re.I,
                )
                candidate["electrode_or_roi"] = (
                    literal_site.group(0).strip() if literal_site else object_value
                )
            candidate["object"] = str(candidate.get("electrode_or_roi") or object_value)

    def _validate_candidate(
        self,
        candidate: dict[str, Any],
        passage: Passage,
        entities: list[Entity],
        *,
        extraction_model: str | None = None,
        extraction_method: Literal["rule", "local_model"] = "rule",
        rule_version: str | None = None,
        prompt_version: str | None = None,
        supplement_reason: str | None = None,
    ) -> EvidenceAssertion:
        subject = str(candidate.get("subject") or "").strip()
        predicate = str(candidate.get("predicate") or "").strip()
        object_value = str(candidate.get("object") or "").strip()
        evidence_text = str(candidate.get("evidence_text") or "").strip()
        if not subject or not predicate or not object_value or not evidence_text:
            raise RagError(ErrorCode.ASSERTION_INVALID, "assertion core fields are incomplete")
        start, end, evidence_text = self._locate_evidence_span(
            passage.text,
            evidence_text,
        )
        if start < 0:
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "evidence_text is not an exact continuous passage substring",
            )
        candidate["evidence_text"] = evidence_text
        # Reject an inferred cortical source before normalization can convert a
        # scalp/electrode statement into an ``observed_over`` relation. This
        # preserves a precise diagnostic for unsafe source-localization claims.
        raw_predicate = str(candidate.get("predicate") or "").strip()
        raw_object = str(candidate.get("object") or "").strip()
        raw_brain_region = str(candidate.get("brain_region") or "").strip()
        if (
            extraction_method == "local_model"
            and raw_predicate == "localized_to"
            and (raw_brain_region or raw_object)
            and (raw_brain_region or raw_object).casefold() not in evidence_text.casefold()
            and re.search(r"\b(?:scalp|electrode|channel|site|topograph)\w*\b", evidence_text, re.I)
            and not _ANATOMICAL_CUES.search(evidence_text)
        ):
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "scalp topography cannot be promoted to an inferred brain source",
            )
        self._normalize_candidate_semantics(candidate, evidence_text)
        subject = str(candidate.get("subject") or "").strip()
        predicate = str(candidate.get("predicate") or "").strip()
        object_value = str(candidate.get("object") or "").strip()
        relation = (self.templates.get("relations") or {}).get(predicate)
        if not isinstance(relation, dict):
            raise RagError(ErrorCode.ASSERTION_INVALID, f"unsupported predicate: {predicate}")
        self._backfill_grounded_qualifiers(candidate, evidence_text)
        for required in relation.get("required", []):
            if not candidate.get(required):
                raise RagError(ErrorCode.ASSERTION_INVALID, f"missing required qualifier: {required}")
        required_any = relation.get("required_any", [])
        if required_any and not any(candidate.get(field) for field in required_any):
            raise RagError(ErrorCode.ASSERTION_INVALID, "required EEG qualifier is missing")
        direction = str(candidate.get("direction") or "none").lower()
        allowed_directions = relation.get("allowed_directions", [])
        if allowed_directions and direction not in allowed_directions:
            raise RagError(ErrorCode.ASSERTION_INVALID, "direction conflicts with relation template")
        confidence = float(candidate.get("extraction_confidence", 0.0))
        minimum = float(self.templates.get("minimum_confidence", 0.55))
        if confidence < minimum:
            raise RagError(ErrorCode.ASSERTION_INVALID, "extraction confidence is below threshold")

        negated = bool(_NEGATION_CUES.search(evidence_text))
        hedged = bool(_HEDGE_CUES.search(evidence_text))
        if predicate == "differs_between" and negated:
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "negated or non-significant comparison cannot become a positive difference assertion",
            )
        statistical_context = self._optional(candidate, "statistical_context")
        if statistical_context and re.sub(r"\s+", "", statistical_context).casefold() not in re.sub(
            r"\s+", "", evidence_text
        ).casefold():
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "statistical context is not literal in evidence_text",
            )
        brain_region = self._optional(candidate, "brain_region")
        if brain_region and brain_region.casefold() not in evidence_text.casefold():
            if re.search(r"\b(?:scalp|electrode|channel|site|topograph)\w*\b", evidence_text, re.I):
                electrode_value = self._optional(candidate, "electrode_or_roi")
                if predicate == "localized_to" and object_value.casefold() == brain_region.casefold() and not electrode_value:
                    raise RagError(
                        ErrorCode.ASSERTION_INVALID,
                        "scalp topography cannot be promoted to an inferred brain source",
                    )
                # Keep the grounded electrode/scalp relation, but discard an alias
                # normalizer's inferred cortical label from every qualifier.
                candidate["brain_region"] = None
                brain_region = None

        self._ensure_qualifier_entities(passage, entities, candidate)
        overlapping_entities = [
            entity
            for entity in entities
            if any(
                mention.char_start < end and mention.char_end > start
                for mention in entity.source_mentions
            )
        ]
        if not overlapping_entities:
            raise RagError(ErrorCode.ASSERTION_INVALID, "assertion has no normalized EEG entity")
        warnings = self._qualifier_warnings(candidate, evidence_text)
        blocking_warning_prefixes = (
            "QUALIFIER_NOT_LITERAL:brain_region",
            "QUALIFIER_NOT_LITERAL:electrode_or_roi",
        )
        if any(
            warning.startswith(blocking_warning_prefixes)
            for warning in warnings
        ):
            raise RagError(
                ErrorCode.ASSERTION_INVALID,
                "spatial qualifier is not literal in evidence_text",
            )

        # Use the complete semantic identity for new assertion IDs. The older
        # offset/core-only scheme omitted qualifiers such as time_window and
        # electrode_or_roi and could collide inside the extraction cache.
        def identity_text(value: Any) -> str:
            return " ".join(str(value or "").split()).casefold()

        electrode_or_roi = self._optional(candidate, "electrode_or_roi") or self._optional(
            candidate,
            "brain_region",
        )
        identity_material = json.dumps(
            [
                passage.source_id,
                passage.passage_id,
                identity_text(subject),
                identity_text(predicate),
                identity_text(object_value),
                identity_text(self._optional(candidate, "time_window")),
                identity_text(self._optional(candidate, "erp_component_or_band")),
                identity_text(self._optional(candidate, "measurement")),
                identity_text(electrode_or_roi),
                identity_text(self._optional(candidate, "paradigm")),
                identity_text(self._optional(candidate, "condition_comparison")),
                identity_text(direction),
                identity_text(self._optional(candidate, "population")),
                identity_text(self._optional(candidate, "statistical_context")),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        assertion_id = f"ast_{hashlib.sha256(identity_material.encode()).hexdigest()[:32]}"
        bindings = self._build_bindings(
            assertion_id=assertion_id,
            candidate=candidate,
            subject=subject,
            object_value=object_value,
            evidence_start=start,
            evidence_end=end,
            entities=overlapping_entities,
        )
        required_roles = {str(item) for item in relation.get("required_roles", [])}
        required_roles_any = {str(item) for item in relation.get("required_roles_any", [])}
        observed_roles = {item.role.value for item in bindings}
        if required_roles and not required_roles.issubset(observed_roles):
            raise RagError(ErrorCode.ASSERTION_INVALID, "required assertion role binding is missing")
        if required_roles_any and not required_roles_any.intersection(observed_roles):
            raise RagError(ErrorCode.ASSERTION_INVALID, "required alternative assertion role is missing")
        if not bindings:
            raise RagError(ErrorCode.ASSERTION_INVALID, "assertion has no valid role binding")
        resolved_extraction_model = extraction_model or (
            self.settings.extraction_model
            if self.settings.assertion_model_configured
            else "multi-sentence-rule-extractor"
        )
        return EvidenceAssertion(
            assertion_id=assertion_id,
            source_id=passage.source_id,
            passage_id=passage.passage_id,
            subject=subject,
            predicate=predicate,
            object=object_value,
            evidence_text=evidence_text,
            evidence_char_start=start,
            evidence_char_end=end,
            paradigm=self._optional(candidate, "paradigm"),
            condition_comparison=self._optional(candidate, "condition_comparison"),
            erp_component_or_band=self._optional(candidate, "erp_component_or_band"),
            measurement=self._optional(candidate, "measurement"),
            time_window=self._optional(candidate, "time_window"),
            electrode_or_roi=electrode_or_roi,
            direction=direction,
            population=self._optional(candidate, "population"),
            statistical_context=self._optional(candidate, "statistical_context"),
            limitations=self._optional(candidate, "limitations"),
            claim_context=str(candidate.get("claim_context") or "result"),
            study_design=self._optional(candidate, "study_design"),
            modality=candidate.get("modality"),
            polarity_convention=self._optional(candidate, "polarity_convention"),
            evidence_type=str(candidate.get("evidence_type") or "literature"),
            extraction_model=resolved_extraction_model,
            extraction_model_version=self.settings.extraction_model_version,
            extraction_method=extraction_method,
            extraction_backend=resolved_extraction_model,
            rule_version=rule_version,
            prompt_version=prompt_version,
            supplement_reason=supplement_reason,
            negated=negated,
            hedged=hedged,
            extraction_confidence=confidence,
            validation_status=ValidationStatus.ACCEPTED,
            validation_warnings=warnings,
            entity_ids=sorted({item.entity_id for item in overlapping_entities}),
            bindings=bindings,
        )

    def _backfill_grounded_qualifiers(
        self,
        candidate: dict[str, Any],
        evidence_text: str,
    ) -> None:
        """Backfill qualifiers only from literal, normalized subject/object values.

        The method never invents a qualifier. A value must appear literally in the
        validated evidence quote and must be recognized by the EEG alias registry or
        a conservative dynamic pattern. This repairs a common model-output mismatch:
        the model puts ``P300`` in ``subject`` but omits the redundant
        ``erp_component_or_band`` field required by the relation schema.
        """

        normalized_evidence = " ".join(evidence_text.split()).casefold()

        def grounded(value: str) -> bool:
            compact = " ".join(value.split()).casefold()
            return bool(compact) and compact in normalized_evidence

        values = [
            str(candidate.get("subject") or "").strip(),
            str(candidate.get("object") or "").strip(),
        ]
        type_to_field = {
            EntityType.ERP_COMPONENT: "erp_component_or_band",
            EntityType.FREQUENCY_BAND: "erp_component_or_band",
            EntityType.MEASUREMENT: "measurement",
            EntityType.COGNITIVE_PROCESS: "cognitive_process",
            EntityType.TOOL_FUNCTION: "tool_function",
            EntityType.PARADIGM: "paradigm",
            EntityType.ELECTRODE_OR_ROI: "electrode_or_roi",
            EntityType.BRAIN_REGION: "brain_region",
            EntityType.POPULATION: "population",
            EntityType.PROCEDURE: "procedure",
            EntityType.PROCEDURE_STEP: "procedure_step",
            EntityType.PARAMETER_SETTING: "parameter_setting",
            EntityType.TIME_WINDOW: "time_window",
        }

        for value in values:
            if not value or not grounded(value):
                continue
            normalized = self.aliases.normalize(value)
            if normalized is None:
                continue
            entity_type, canonical_name, _confidence = normalized
            field_name = type_to_field.get(entity_type)
            if field_name and not candidate.get(field_name):
                candidate[field_name] = canonical_name

        if not candidate.get("measurement"):
            for value in values:
                if not grounded(value):
                    continue
                match = _MEASUREMENT_RE.fullmatch(value)
                if match:
                    candidate["measurement"] = match.group(1).casefold()
                    break

        if not candidate.get("time_window"):
            for value in values:
                if grounded(value) and _TIME_WINDOW_RE.fullmatch(value):
                    candidate["time_window"] = _normalize_time_window(value)
                    break

        if not candidate.get("condition_comparison"):
            object_value = str(candidate.get("object") or "").strip()
            if grounded(object_value) and re.search(
                r"\b(?:versus|vs\.?|compared with|relative to|than)\b",
                object_value,
                re.I,
            ):
                candidate["condition_comparison"] = object_value

    def _build_bindings(
        self,
        *,
        assertion_id: str,
        candidate: dict[str, Any],
        subject: str,
        object_value: str,
        evidence_start: int,
        evidence_end: int,
        entities: list[Entity],
    ) -> list[AssertionBinding]:
        field_roles = {
            "paradigm": AssertionRole.PARADIGM,
            "condition_comparison": AssertionRole.CONDITION,
            "erp_component_or_band": AssertionRole.ERP_COMPONENT_OR_BAND,
            "measurement": AssertionRole.MEASUREMENT,
            "time_window": AssertionRole.TIME_WINDOW,
            "electrode_or_roi": AssertionRole.ELECTRODE_OR_ROI,
            "brain_region": AssertionRole.BRAIN_REGION,
            "population": AssertionRole.POPULATION,
            "statistical_context": AssertionRole.STATISTICAL_METHOD,
            "cognitive_process": AssertionRole.COGNITIVE_PROCESS,
            "tool_function": AssertionRole.TOOL_FUNCTION,
            "procedure": AssertionRole.PROCEDURE,
            "procedure_step": AssertionRole.PROCEDURE_STEP,
            "parameter_setting": AssertionRole.PARAMETER_SETTING,
        }
        candidate_values = {
            role: str(candidate.get(field) or "").casefold()
            for field, role in field_roles.items()
        }
        subject_folded = subject.casefold()
        object_folded = object_value.casefold()
        bindings: list[AssertionBinding] = []
        seen: set[tuple[str, AssertionRole, int | None]] = set()
        for entity in entities:
            role = self._default_role(entity.entity_type)
            terms = {entity.canonical_name.casefold(), *(item.casefold() for item in entity.aliases)}
            terms.discard("")
            if any(term in subject_folded for term in terms):
                role = (
                    AssertionRole.ERP_COMPONENT_OR_BAND
                    if entity.entity_type in {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}
                    else AssertionRole.SUBJECT
                )
            elif any(term in object_folded for term in terms):
                role = self._default_role(entity.entity_type) if entity.entity_type not in {EntityType.CONDITION} else AssertionRole.CONDITION
            for candidate_role, value in candidate_values.items():
                if value and any(term in value or value in term for term in terms):
                    role = candidate_role
                    break
            mentions = [
                mention
                for mention in entity.source_mentions
                if mention.char_start < evidence_end and mention.char_end > evidence_start
            ]
            for mention in mentions or [None]:
                key = (entity.entity_id, role, mention.char_start if mention else None)
                if key in seen:
                    continue
                seen.add(key)
                bindings.append(
                    AssertionBinding(
                        assertion_id=assertion_id,
                        entity_id=entity.entity_id,
                        role=role,
                        mention_text=mention.text if mention else entity.canonical_name,
                        mention_start=mention.char_start if mention else None,
                        mention_end=mention.char_end if mention else None,
                        binding_confidence=entity.normalization_confidence,
                    )
                )
        return sorted(bindings, key=lambda item: (item.role.value, item.entity_id, item.mention_start or -1))

    def _ensure_qualifier_entities(
        self,
        passage: Passage,
        entities: list[Entity],
        candidate: dict[str, Any],
    ) -> None:
        mapping = {
            "paradigm": EntityType.PARADIGM,
            "erp_component_or_band": EntityType.ERP_COMPONENT,
            "measurement": EntityType.MEASUREMENT,
            "time_window": EntityType.TIME_WINDOW,
            "electrode_or_roi": EntityType.ELECTRODE_OR_ROI,
            "brain_region": EntityType.BRAIN_REGION,
            "population": EntityType.POPULATION,
            "cognitive_process": EntityType.COGNITIVE_PROCESS,
            "tool_function": EntityType.TOOL_FUNCTION,
            "procedure": EntityType.PROCEDURE,
            "procedure_step": EntityType.PROCEDURE_STEP,
            "parameter_setting": EntityType.PARAMETER_SETTING,
        }
        for field, entity_type in mapping.items():
            self.aliases.ensure_entity(passage, entities, self._optional(candidate, field), entity_type)
        condition = self._optional(candidate, "condition_comparison")
        if condition:
            for part in re.split(r"\s+(?:vs\.?|versus|compared with)\s+", condition, flags=re.I):
                self.aliases.ensure_entity(passage, entities, part.strip(), EntityType.CONDITION)

    def _qualifier_warnings(self, candidate: dict[str, Any], evidence_text: str) -> list[str]:
        warnings: list[str] = []
        evidence_match = _TIME_WINDOW_RE.search(evidence_text)
        candidate_time = self._optional(candidate, "time_window")
        evidence_bounds = (
            _time_range_bounds(evidence_match.group(0)) if evidence_match else None
        )
        candidate_bounds = _time_range_bounds(candidate_time) if candidate_time else None
        collapsed_time_range = False
        if evidence_bounds and candidate_time and candidate_bounds is None:
            point = _normalize_time_window(candidate_time).casefold()
            lower = f"{evidence_bounds[0]} {evidence_bounds[2]}".casefold()
            upper = f"{evidence_bounds[1]} {evidence_bounds[2]}".casefold()
            if point in {lower, upper}:
                collapsed_time_range = True
                warnings.append("TIME_RANGE_COLLAPSED_TO_SINGLE_BOUND")
        for field in (
            "time_window",
            "electrode_or_roi",
            "brain_region",
            "paradigm",
            "condition_comparison",
        ):
            value = self._optional(candidate, field)
            if not value:
                continue
            if field == "time_window":
                if collapsed_time_range:
                    continue
                literal_match = _TIME_WINDOW_RE.search(evidence_text)
                if (
                    literal_match
                    and _normalize_time_window(literal_match.group(0))
                    == _normalize_time_window(value)
                ):
                    continue
            alternatives = [
                part.strip()
                for part in re.split(r",|\bvs\.?\b", value, flags=re.I)
                if part.strip()
            ]
            if not any(part.casefold() in evidence_text.casefold() for part in alternatives):
                normalized = self.aliases.normalize(value)
                if not normalized or normalized[1].casefold() not in evidence_text.casefold():
                    warnings.append(f"QUALIFIER_NOT_LITERAL:{field}")
        return warnings

    @staticmethod
    def _sentence_windows(text: str, max_sentences: int) -> list[tuple[int, int, str]]:
        sentences = [
            (match.start(), match.end(), match.group(0).strip())
            for match in _SENTENCE_RE.finditer(text)
            if match.group(0).strip()
        ]
        windows: list[tuple[int, int, str]] = []
        for index in range(len(sentences)):
            for width in range(1, max(1, max_sentences) + 1):
                if index + width > len(sentences):
                    break
                start = sentences[index][0]
                end = sentences[index + width - 1][1]
                evidence = text[start:end].strip()
                if len(evidence) >= 25:
                    actual_start = text.find(evidence, start, end + 1)
                    windows.append((actual_start, actual_start + len(evidence), evidence))
        # Prefer the shortest sufficient window first; validation/dedup keeps the best facts.
        windows.sort(key=lambda item: (item[0], item[1] - item[0]))
        return windows

    @staticmethod
    def _first_entity(entities: Iterable[Entity], entity_type: EntityType) -> str | None:
        return next((item.canonical_name for item in entities if item.entity_type is entity_type), None)

    @staticmethod
    def _claim_context(text: str) -> str:
        if _HYPOTHESIS_CUES.search(text):
            return "hypothesis"
        if _LIMITATION_CUES.search(text):
            return "limitation"
        if _RECOMMENDATION_CUES.search(text):
            return "recommendation"
        if _METHOD_CUES.search(text) and not _RESULT_CUES.search(text):
            return "method"
        if _BACKGROUND_CUES.search(text) and not _STAT_RE.search(text):
            return "background"
        return "result"

    @staticmethod
    def _modality(entities: Sequence[Entity], text: str) -> str:
        folded = text.casefold()
        if any(item.entity_type is EntityType.ERP_COMPONENT for item in entities):
            return "ERP"
        if "time-frequency" in folded or "time frequency" in folded or "ersp" in folded:
            return "TFR"
        if "connectivity" in folded or "coherence" in folded:
            return "connectivity"
        return "EEG"

    @staticmethod
    def _rule_confidence(
        *,
        context: str,
        has_stat: bool,
        has_time: bool,
        has_topography: bool,
        has_paradigm: bool,
    ) -> float:
        score = 0.60
        score += 0.08 if has_stat else 0.0
        score += 0.06 if has_time else 0.0
        score += 0.06 if has_topography else 0.0
        score += 0.04 if has_paradigm else 0.0
        score -= 0.05 if context == "background" else 0.0
        return min(0.86, max(0.55, score))

    @staticmethod
    def _default_role(entity_type: EntityType) -> AssertionRole:
        mapping = {
            EntityType.ERP_COMPONENT: AssertionRole.ERP_COMPONENT_OR_BAND,
            EntityType.FREQUENCY_BAND: AssertionRole.ERP_COMPONENT_OR_BAND,
            EntityType.BRAIN_REGION: AssertionRole.BRAIN_REGION,
            EntityType.ELECTRODE_OR_ROI: AssertionRole.ELECTRODE_OR_ROI,
            EntityType.TIME_WINDOW: AssertionRole.TIME_WINDOW,
            EntityType.PARADIGM: AssertionRole.PARADIGM,
            EntityType.CONDITION: AssertionRole.CONDITION,
            EntityType.COGNITIVE_PROCESS: AssertionRole.COGNITIVE_PROCESS,
            EntityType.MEASUREMENT: AssertionRole.MEASUREMENT,
            EntityType.STATISTICAL_METHOD: AssertionRole.STATISTICAL_METHOD,
            EntityType.TOOL_FUNCTION: AssertionRole.TOOL_FUNCTION,
            EntityType.POPULATION: AssertionRole.POPULATION,
            EntityType.PROCEDURE: AssertionRole.PROCEDURE,
            EntityType.PROCEDURE_STEP: AssertionRole.PROCEDURE_STEP,
            EntityType.PARAMETER_SETTING: AssertionRole.PARAMETER_SETTING,
            EntityType.SIGNAL_FEATURE: AssertionRole.SIGNAL_FEATURE,
        }
        return mapping.get(entity_type, AssertionRole.SUPPORTING_ENTITY)

    @staticmethod
    def _optional(candidate: dict[str, Any], field: str) -> str | None:
        value = candidate.get(field)
        if value is None:
            return None
        text = str(value).strip()
        return text or None
