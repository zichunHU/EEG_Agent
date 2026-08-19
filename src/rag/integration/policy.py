"""Deterministic policy hints for conditional, budgeted RAG use."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RagPolicyDecision:
    should_retrieve: bool
    reason: str


_DOMAIN_TERMS = (
    "eeg",
    "erp",
    "tfr",
    "p300",
    "p3b",
    "n2",
    "n200",
    "n400",
    "ern",
    "lpp",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "脑电",
    "成分",
    "时间窗",
    "频段",
    "额中线",
    "冲突监控",
    "认知控制",
    "语义加工",
    "注意",
    "工作记忆",
)

_INTERPRETATION_TERMS = (
    "解释",
    "含义",
    "意味着",
    "说明什么",
    "为什么",
    "机制",
    "依据",
    "文献",
    "引用",
    "支持",
    "关系",
    "相关",
    "讨论",
    "interpret",
    "meaning",
    "mechanism",
    "why",
    "literature",
    "citation",
    "evidence",
    "associated with",
    "relationship",
)

_PURE_OBSERVATION_TERMS = (
    "采样率",
    "通道数",
    "试次数",
    "文件大小",
    "显著性是多少",
    "p值是多少",
    "读取",
    "列出文件",
    "sampling rate",
    "channel count",
    "trial count",
)

_CAUSAL_OR_STRONG_TERMS = (
    "导致",
    "证明",
    "表明",
    "必然",
    "因果",
    "增强了",
    "减弱了",
    "causes",
    "proves",
    "demonstrates",
    "therefore",
)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def needs_literature_evidence(text: str, evidence_mode: Any = "auto") -> bool:
    """Return whether a task crosses from observed facts into domain interpretation."""

    mode = getattr(evidence_mode, "value", evidence_mode)
    if mode == "disabled":
        return False
    normalized = _normalized(text)
    if not normalized:
        return False
    if any(term in normalized for term in _PURE_OBSERVATION_TERMS) and not any(
        term in normalized for term in _INTERPRETATION_TERMS
    ):
        return False
    domain_hit = any(term in normalized for term in _DOMAIN_TERMS)
    interpretation_hit = any(term in normalized for term in _INTERPRETATION_TERMS)
    if mode == "required" and domain_hit:
        return True
    return domain_hit and interpretation_hit


def is_consequential_claim(text: str) -> bool:
    normalized = _normalized(text)
    return any(term in normalized for term in _CAUSAL_OR_STRONG_TERMS)


def decide_rag_use(
    *,
    goal: str,
    user_focus: str | None,
    evidence_mode: Any,
    available_tools: set[str],
    prior_rag_calls: int,
    max_calls_per_run: int,
    already_has_evidence: bool,
) -> RagPolicyDecision:
    """Apply deterministic gates before a mock Planner elects to retrieve.

    The real LLM Planner receives the same rules in its system prompt.  This
    helper makes offline behavior and regression tests deterministic.
    """

    mode = getattr(evidence_mode, "value", evidence_mode)
    if mode == "disabled":
        return RagPolicyDecision(False, "Run constraints explicitly disable RAG.")
    if "rag_retrieve" not in available_tools:
        return RagPolicyDecision(False, "RAG tool is not registered for this deployment.")
    # Existing evidence is not a hard stop. After the mandatory report-boundary
    # retrieval, additional calls are deliberately left to the Planner/LLM when
    # it judges that an important aspect is still missing. Keep the argument for
    # compatibility with deterministic/mock callers, but do not reuse/suppress a
    # later retrieval solely because one successful bundle already exists.
    del already_has_evidence
    if prior_rag_calls >= max_calls_per_run:
        return RagPolicyDecision(False, "The per-run RAG call budget has been exhausted.")
    combined = " ".join(item for item in (goal, user_focus or "") if item)
    if not needs_literature_evidence(combined, mode):
        return RagPolicyDecision(
            False, "The task does not require literature-backed interpretation."
        )
    return RagPolicyDecision(
        True,
        "The task asks for an EEG-domain interpretation that requires traceable "
        "literature evidence.",
    )
