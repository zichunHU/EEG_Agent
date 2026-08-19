"""Deterministic EEG query-to-graph planning.

The planner deliberately uses a constrained vocabulary. LLMs may be added as an
optional upstream parser later, but every result must validate against this model
before it is allowed to influence graph traversal.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag.component_context import infer_component_intent
from rag.models import (
    AssertionRole,
    EntityMatch,
    EntityType,
    QueryGraphPlan,
    QueryRoute,
    RunAnalysisContext,
)

_ALL_SCIENTIFIC_PREDICATES = [
    "associated_with",
    "differs_between",
    "localized_to",
    "observed_over",
    "characterized_by",
    "occurs_within",
    "observed_in",
    "predicts",
    "reflects",
]

_RELATION_CUES = (
    "关系",
    "关联",
    "相关",
    "联系",
    "机制",
    "反映",
    "预测",
    "解释",
    "支持",
    "为什么",
    "通过什么",
    "relationship",
    "relation",
    "associated",
    "association",
    "correlat",
    "mechanism",
    "reflect",
    "predict",
    "explain",
    "support",
    "linked",
    "link between",
    "why",
    "how does",
    "how do",
)


def _contains(text: str, terms: Sequence[str]) -> bool:
    folded = text.casefold()
    return any(term.casefold() in folded for term in terms)


class EEGQueryGraphPlanner:
    """Build a bounded, role-aware query plan without unconstrained generation."""

    version = "llamaindex-eeg-plan-v7"

    def plan(
        self,
        query: str,
        route: QueryRoute,
        entity_matches: Sequence[EntityMatch],
        *,
        run_context: RunAnalysisContext | None = None,
        max_depth: int = 1,
        max_query_variants: int = 5,
    ) -> QueryGraphPlan:
        del max_query_variants
        seed_ids = list(dict.fromkeys(match.entity_id for match in entity_matches))
        roles: set[AssertionRole] = {
            self._role_for_entity_type(match.entity_type) for match in entity_matches
        }
        requested_types: set[EntityType] = set()
        predicates: set[str] = set()

        if route is QueryRoute.TOOL_DOCUMENTATION:
            roles.update(
                {
                    AssertionRole.TOOL_FUNCTION,
                    AssertionRole.OPERATION,
                    AssertionRole.PARAMETER,
                    AssertionRole.PROCEDURE,
                    AssertionRole.PROCEDURE_STEP,
                    AssertionRole.PARAMETER_SETTING,
                    AssertionRole.SUPPORTING_ENTITY,
                }
            )
            predicates.update({"associated_with", "localized_to", "has_step", "has_parameter"})
        else:
            predicates.update(_ALL_SCIENTIFIC_PREDICATES)

        if _contains(query, ["时间窗", "潜伏期", "latency", "time window", "when", "毫秒", "ms"]):
            roles.add(AssertionRole.TIME_WINDOW)
            requested_types.add(EntityType.TIME_WINDOW)
        if _contains(query, ["电极", "导联", "脑区", "头皮", "electrode", "roi", "region", "topograph"]):
            roles.update({AssertionRole.ELECTRODE_OR_ROI, AssertionRole.SUPPORTING_ENTITY})
            requested_types.update({EntityType.ELECTRODE_OR_ROI, EntityType.BRAIN_REGION})
            predicates.update({"localized_to", "characterized_by"})
        if _contains(query, ["波幅", "振幅", "功率", "潜伏期", "连接", "amplitude", "power", "latency", "connectivity", "measure"]):
            roles.add(AssertionRole.MEASUREMENT)
            requested_types.add(EntityType.MEASUREMENT)
        if _contains(query, ["机制", "认知", "反映", "代表", "mechanism", "cognitive", "reflect", "process"]):
            roles.update({AssertionRole.COGNITIVE_PROCESS, AssertionRole.OBJECT})
            requested_types.add(EntityType.COGNITIVE_PROCESS)
            predicates.update({"reflects", "associated_with", "characterized_by"})
        if _contains(query, ["差异", "比较", "更大", "更小", "显著", "difference", "compare", "versus", " vs ", "increased", "decreased"]):
            roles.update({AssertionRole.CONDITION, AssertionRole.MEASUREMENT})
            predicates = {"differs_between"}
        if _contains(query, ["预测", "predict", "correlat", "相关"]):
            predicates.update({"predicts", "associated_with"})
        if _contains(query, ["参数", "设置", "阈值", "频率", "parameter", "setting", "cutoff", "frequency", "order"]):
            roles.update({AssertionRole.PARAMETER, AssertionRole.PARAMETER_SETTING, AssertionRole.TOOL_FUNCTION})
        if _contains(query, ["人群", "被试", "患者", "健康", "population", "participant", "patient", "healthy"]):
            roles.add(AssertionRole.POPULATION)
            requested_types.add(EntityType.POPULATION)

        query_paradigm: str | None = None
        if _contains(
            query,
            [
                "用户界面",
                "图形界面",
                "graphical user interface",
                "user interface",
                "human-computer interaction",
                "hci",
                "ui",
            ],
        ):
            query_paradigm = "UI/HCI"
            roles.add(AssertionRole.PARADIGM)
            requested_types.add(EntityType.PARADIGM)

        query_population: str | None = None
        if _contains(
            query,
            [
                "单被试",
                "单个被试",
                "个体水平",
                "single-subject",
                "single subject",
                "single participant",
                "individual-level",
            ],
        ):
            query_population = "single-subject"
            roles.add(AssertionRole.POPULATION)
            requested_types.add(EntityType.POPULATION)

        context = run_context
        conditions = (
            list(context.focus_conditions or context.conditions)
            if context
            else []
        )
        component_names = list(
            dict.fromkeys(
                match.canonical_name
                for match in entity_matches
                if match.entity_type is EntityType.ERP_COMPONENT
            )
        )
        frequency_bands = list(
            dict.fromkeys(
                match.canonical_name
                for match in entity_matches
                if match.entity_type is EntityType.FREQUENCY_BAND
            )
        )
        if context:
            if context.focus_components:
                component_names = list(
                    dict.fromkeys([*context.focus_components, *component_names])
                )
            else:
                component_value = context.erp_results.get("component")
                if component_value:
                    component_names = list(
                        dict.fromkeys([*component_names, str(component_value)])
                    )
            if context.focus_frequency_bands:
                frequency_bands = list(
                    dict.fromkeys([*context.focus_frequency_bands, *frequency_bands])
                )
        inferred = self._inferred_context(entity_matches)
        if inferred["condition"] and inferred["condition"] not in conditions:
            conditions.append(inferred["condition"])
        component_intent = infer_component_intent(query)
        relation_signals = self._relation_signals(
            query,
            entity_matches,
            requested_types=requested_types,
            run_context=run_context,
        )
        return QueryGraphPlan(
            route=route,
            seed_entity_ids=seed_ids,
            requested_entity_types=sorted(requested_types, key=lambda item: item.value),
            allowed_predicates=sorted(predicates),
            allowed_roles=sorted(roles, key=lambda item: item.value),
            paradigm=(
                context.paradigm
                if context and context.paradigm
                else query_paradigm or inferred["paradigm"]
            ),
            conditions=conditions,
            measurement=(
                self._first_key(context.erp_results, "measurement")
                if context and self._first_key(context.erp_results, "measurement")
                else inferred["measurement"]
            ),
            time_window=(
                context.time_windows[0]
                if context and context.time_windows
                else inferred["time_window"]
            ),
            electrode_or_roi=(
                context.electrodes_or_rois[0]
                if context and context.electrodes_or_rois
                else inferred["electrode_or_roi"]
            ),
            population=query_population or inferred["population"],
            component_names=component_names,
            frequency_bands=frequency_bands,
            preferred_component_context=component_intent.preferred,
            compatible_component_contexts=list(component_intent.compatible),
            disfavored_component_contexts=list(component_intent.disfavored),
            strict_component_context=(
                component_intent.strict or len(component_names) == 1
            ),
            requires_relation_reasoning=bool(relation_signals),
            relation_signals=relation_signals,
            max_depth=max_depth,
            planner_version=self.version,
        )

    @staticmethod
    def _relation_signals(
        query: str,
        entity_matches: Sequence[EntityMatch],
        *,
        requested_types: set[EntityType],
        run_context: RunAnalysisContext | None,
    ) -> list[str]:
        """Detect relation/cross-entity questions without an unconstrained LLM call."""

        signals: list[str] = []
        folded = query.casefold()
        if any(cue.casefold() in folded for cue in _RELATION_CUES):
            signals.append("relation_cue")

        matched_types = {match.entity_type for match in entity_matches}
        if len(matched_types) >= 2:
            signals.append("multiple_entity_types")

        relation_target_types = {
            EntityType.BRAIN_REGION,
            EntityType.ELECTRODE_OR_ROI,
            EntityType.PARADIGM,
            EntityType.CONDITION,
            EntityType.COGNITIVE_PROCESS,
            EntityType.MEASUREMENT,
            EntityType.POPULATION,
        }
        has_signal_entity = bool(
            matched_types.intersection(
                {EntityType.ERP_COMPONENT, EntityType.FREQUENCY_BAND}
            )
        )
        if has_signal_entity and requested_types.intersection(relation_target_types):
            signals.append("signal_to_requested_entity_type")

        if run_context is not None and (
            run_context.paradigm
            or run_context.conditions
            or run_context.electrodes_or_rois
            or run_context.time_windows
        ) and any(
            cue in folded
            for cue in ("支持", "解释", "关系", "机制", "support", "explain", "relation", "mechanism")
        ):
            signals.append("run_context_relation")

        return list(dict.fromkeys(signals))

    @staticmethod
    def _first_key(payload: dict[str, object], key: str) -> str | None:
        value = payload.get(key)
        return str(value) if value is not None else None

    @staticmethod
    def _role_for_entity_type(entity_type: EntityType) -> AssertionRole:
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
    def _inferred_context(entity_matches: Sequence[EntityMatch]) -> dict[str, str | None]:
        """Promote typed query entities into deterministic graph constraints.

        Seed IDs alone are not enough for context scoring: a Paradigm seed such
        as Oddball must also constrain the assertion's ``paradigm`` property.
        The first exact/high-confidence match of each supported type is used so
        the planner stays deterministic and auditable.
        """

        keys = {
            EntityType.PARADIGM: "paradigm",
            EntityType.CONDITION: "condition",
            EntityType.MEASUREMENT: "measurement",
            EntityType.TIME_WINDOW: "time_window",
            EntityType.ELECTRODE_OR_ROI: "electrode_or_roi",
            EntityType.BRAIN_REGION: "electrode_or_roi",
            EntityType.POPULATION: "population",
        }
        result: dict[str, str | None] = {
            "paradigm": None,
            "condition": None,
            "measurement": None,
            "time_window": None,
            "electrode_or_roi": None,
            "population": None,
        }
        ordered = sorted(
            entity_matches,
            key=lambda item: (-item.confidence, item.entity_type.value, item.canonical_name),
        )
        for match in ordered:
            key = keys.get(match.entity_type)
            if key and result[key] is None:
                result[key] = match.canonical_name
        return result
