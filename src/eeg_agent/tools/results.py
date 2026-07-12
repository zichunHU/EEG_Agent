"""Deterministic parsing of user-provided statistical result tables."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from eeg_agent.domain import PermissionLevel, ToolSpec
from eeg_agent.workspace import WorkspaceError

from .base import ToolContext
from .builtins import ToolInput, WriteArtifactInput, WriteArtifactTool


class ParseResultTableInput(ToolInput):
    path: str = Field(min_length=1, max_length=500)
    alpha: float = Field(default=0.05, gt=0, lt=1)


class StatisticalFact(BaseModel):
    row: int
    conditions: list[str]
    component: str | None = None
    time_window_ms: list[float] | None = None
    channel_or_roi: list[str]
    difference: float | None = None
    difference_direction: str | None = None
    p_value: float | None = None
    p_operator: str = ""
    effect_size: dict[str, str | float] | None = None
    significant: bool | None = None
    alpha: float


class ParseResultTableOutput(BaseModel):
    source_path: str
    rows: int
    columns: list[str]
    statistical_facts: list[StatisticalFact]
    extraction_coverage: dict[str, float]
    artifact_path: str
    guardrail: str


class ParseResultTableTool:
    input_model: type[BaseModel] = ParseResultTableInput
    output_model: type[BaseModel] = ParseResultTableOutput
    spec = ToolSpec(
        name="parse_result_table",
        description=(
            "Parse a CSV, TSV, XLSX, or JSON result table into evidence facts without "
            "inventing missing values."
        ),
        input_schema=ParseResultTableInput.model_json_schema(),
        output_schema=ParseResultTableOutput.model_json_schema(),
        permission_level=PermissionLevel.AUTO,
        timeout_seconds=30,
        max_result_size=100_000,
        required_skill="input-triage",
    )

    async def execute(self, tool_input: BaseModel, context: ToolContext) -> BaseModel:
        request = ParseResultTableInput.model_validate(tool_input)
        path = context.workspace.resolve_relative(context.run_id, request.path)
        if not path.is_file() or path.is_symlink():
            raise WorkspaceError("Result table does not exist or is not a regular file")
        frame = self._read(path)
        frame.columns = [str(column).strip() for column in frame.columns]
        facts = self._facts(frame.head(2000), request.alpha)
        coverage_fields = (
            "conditions",
            "time_window_ms",
            "channel_or_roi",
            "difference_direction",
            "p_value",
            "effect_size",
            "significant",
        )
        denominator = len(facts)
        coverage = {
            field: (
                sum(self._present(getattr(fact, field)) for fact in facts) / denominator
                if denominator
                else 0.0
            )
            for field in coverage_fields
        }
        payload = ParseResultTableOutput(
            source_path=request.path,
            rows=len(frame),
            columns=list(frame.columns),
            statistical_facts=facts,
            extraction_coverage=coverage,
            artifact_path="artifacts/parsed_results.json",
            guardrail=(
                "Significance is derived from an explicit flag or normalized p value; "
                "missing fields remain unknown."
            ),
        )
        await WriteArtifactTool().execute(
            WriteArtifactInput(
                name="parsed_results.json",
                content=json.dumps(payload.model_dump(mode="json"), ensure_ascii=False, indent=2),
                description="Normalized statistical evidence facts",
            ),
            context,
        )
        return payload

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, sep=None, engine="python")
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if suffix == ".xlsx":
            return pd.read_excel(path)
        if suffix == ".json":
            return pd.read_json(path)
        raise WorkspaceError(f"Unsupported result table format: {suffix}")

    @classmethod
    def _facts(cls, frame: pd.DataFrame, alpha: float) -> list[StatisticalFact]:
        columns: dict[str, str] = {cls._normal(column): str(column) for column in frame.columns}

        def find(*aliases: str) -> str | None:
            for alias in aliases:
                if cls._normal(alias) in columns:
                    return columns[cls._normal(alias)]
            for normalized, original in columns.items():
                if any(cls._normal(alias) in normalized for alias in aliases):
                    return original
            return None

        mapped = {
            "contrast": find("contrast", "comparison", "比较", "对比", "condition", "条件"),
            "component": find("component", "erp component", "成分", "指标"),
            "window": find("time window", "window", "时间窗", "时窗"),
            "roi": find("channel/roi", "channel", "roi", "electrode", "通道", "电极", "脑区"),
            "difference": find("difference", "mean difference", "均值差", "差值"),
            "direction": find("direction", "difference direction", "差异方向", "趋势"),
            "p": find("p", "p value", "p值", "显著性概率"),
            "effect": find("cohen d", "hedges g", "effect size", "效应量", "效应值"),
            "significant": find("significant", "significance", "是否显著", "显著"),
        }

        facts: list[StatisticalFact] = []
        for row_number, (_, row) in enumerate(frame.iterrows()):

            def value(key: str, current_row: pd.Series[Any] = row) -> Any:
                return cls._value(current_row, mapped[key])

            contrast = value("contrast")
            conditions = cls._conditions(contrast)
            difference, _ = cls._number(value("difference"))
            p_value, p_operator = cls._number(value("p"))
            explicit_significance = cls._boolean(value("significant"))
            significant = (
                explicit_significance
                if explicit_significance is not None
                else p_value < alpha
                if p_value is not None
                else None
            )
            effect_value, _ = cls._number(value("effect"))
            effect_type = cls._effect_type(mapped["effect"])
            direction_raw = value("direction")
            direction = str(direction_raw).strip() if direction_raw is not None else None
            if direction is None and difference is not None and len(conditions) >= 2:
                symbol = ">" if difference > 0 else "<" if difference < 0 else "="
                direction = f"{conditions[0]} {symbol} {conditions[1]}"
            roi = value("roi")
            fact = StatisticalFact(
                row=row_number,
                conditions=conditions,
                component=str(value("component")).strip()
                if value("component") is not None
                else None,
                time_window_ms=cls._window(value("window")),
                channel_or_roi=(
                    [item.strip() for item in re.split(r"[,;/，、]+", str(roi)) if item.strip()]
                    if roi is not None
                    else []
                ),
                difference=difference,
                difference_direction=direction,
                p_value=p_value,
                p_operator=p_operator,
                effect_size=(
                    {"type": effect_type, "value": effect_value}
                    if effect_value is not None
                    else None
                ),
                significant=significant,
                alpha=alpha,
            )
            if any(
                (
                    fact.conditions,
                    fact.component,
                    fact.time_window_ms,
                    fact.channel_or_roi,
                    fact.p_value is not None,
                    fact.effect_size,
                )
            ):
                facts.append(fact)
        return facts

    @staticmethod
    def _normal(value: Any) -> str:
        return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(value).strip().lower())

    @staticmethod
    def _value(row: pd.Series[Any], column: str | None) -> Any:
        if column is None:
            return None
        value = row[column]
        return None if pd.isna(value) else value.item() if hasattr(value, "item") else value

    @staticmethod
    def _number(value: Any) -> tuple[float | None, str]:
        if value is None:
            return None, ""
        match = re.search(
            r"(<=|>=|<|>|=)?\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)",
            str(value).strip().lower().replace("−", "-"),
        )
        if not match:
            return None, ""
        return float(match.group(2)), match.group(1) or "="

    @staticmethod
    def _conditions(value: Any) -> list[str]:
        if value is None:
            return []
        parts = re.split(
            r"\s+(?:vs\.?|versus)\s+|\s*[−–—>]\s*|\s+-\s+|\s*对比\s*|\s*与\s*",
            str(value),
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        return [item.strip() for item in parts if item.strip()]

    @staticmethod
    def _window(value: Any) -> list[float] | None:
        if value is None:
            return None
        match = re.search(
            r"(-?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:-|–|—|to)\s*"
            r"(-?(?:\d+(?:\.\d*)?|\.\d+))",
            str(value).replace("−", "-"),
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        start, end = float(match.group(1)), float(match.group(2))
        return [min(start, end), max(start, end)]

    @staticmethod
    def _boolean(value: Any) -> bool | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in {"true", "yes", "1", "significant", "sig", "显著", "是", "*", "**", "***"}:
            return True
        if text in {"false", "no", "0", "ns", "n.s.", "not significant", "不显著", "否"}:
            return False
        return None

    @classmethod
    def _effect_type(cls, column: str | None) -> str:
        normalized = cls._normal(column or "")
        if "cohen" in normalized:
            return "cohen_d"
        if "hedges" in normalized:
            return "hedges_g"
        return "unspecified"

    @staticmethod
    def _present(value: Any) -> int:
        return int(value is not None and value != [] and value != "")
