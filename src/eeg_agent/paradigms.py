"""Validated, file-backed EEG paradigm configurations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def normalize_event_code(value: str) -> str:
    """Normalize common BrainVision/EEGLAB event labels without assuming numeric codes."""

    text = value.strip()
    if "/" in text:
        prefix, remainder = text.split("/", 1)
        if prefix.casefold() in {"stimulus", "response"}:
            text = remainder
    text = text.strip()
    match = re.fullmatch(r"s\s*(\d+)", text, flags=re.IGNORECASE)
    return match.group(1) if match else text


def apply_event_mapping(
    paradigm: ParadigmConfig,
    event_mapping: dict[str, str],
) -> ParadigmConfig:
    """Return a validated run-scoped paradigm with confirmed event aliases applied.

    The file-backed paradigm remains unchanged.  Mappings whose values name a
    configured condition extend that condition's accepted event codes; response
    mappings are also reflected in the corresponding response lists.
    """

    if not event_mapping:
        return paradigm
    payload = paradigm.model_dump(mode="json")
    events = payload["events"]
    conditions = payload["conditions"]
    responses = payload["responses"]
    for raw_code, raw_meaning in event_mapping.items():
        code = normalize_event_code(str(raw_code))
        meaning = str(raw_meaning).strip().casefold()
        if not code or not meaning:
            continue
        events[code] = meaning
        if meaning in conditions:
            codes = conditions[meaning]["event_codes"]
            if code not in codes:
                codes.append(code)
        elif meaning in {"correct", "correct_response"}:
            if code not in responses["correct"]:
                responses["correct"].append(code)
        elif meaning in {"incorrect", "error", "incorrect_response"}:
            if code not in responses["incorrect"]:
                responses["incorrect"].append(code)
        elif meaning == "boundary":
            if code not in responses["boundary"]:
                responses["boundary"].append(code)
    return ParadigmConfig.model_validate(payload)


class ParadigmModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ParadigmCondition(ParadigmModel):
    label: str = Field(min_length=1, max_length=200)
    event_codes: list[str] = Field(min_length=1)
    role: Literal["reference", "target", "comparison", "other"] = "other"


class ParadigmResponses(ParadigmModel):
    correct: list[str] = Field(default_factory=list)
    incorrect: list[str] = Field(default_factory=list)
    boundary: list[str] = Field(default_factory=lambda: ["boundary"])
    attach_to_condition_epochs: bool = False


class RecordingConfig(ParadigmModel):
    crop_after_balanced_block: bool = False
    block_boundary_events: list[str] = Field(default_factory=list)


class ErpComponentConfig(ParadigmModel):
    time_window_seconds: tuple[float, float]
    roi_channels: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.time_window_seconds[0] >= self.time_window_seconds[1]:
            raise ValueError("ERP component time window must increase")
        return self


class ErpConfig(ParadigmModel):
    conditions: list[str] = Field(min_length=1)
    epoch_window_seconds: tuple[float, float]
    baseline_window_seconds: tuple[float, float]
    reference_condition: str | None = None
    components: dict[str, ErpComponentConfig] = Field(min_length=1)
    aggregates: dict[str, list[str]] = Field(default_factory=dict)
    plot_channels: list[str] = Field(min_length=1)
    difference_channel: str | None = None
    topography_times_seconds: list[float]
    bootstrap_iterations: int = Field(ge=100, le=20_000)
    permutation_iterations: int = Field(ge=100, le=50_000)
    random_seed: int = Field(ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def validate_windows(self) -> Self:
        if self.epoch_window_seconds[0] >= self.epoch_window_seconds[1]:
            raise ValueError("ERP epoch window must increase")
        if self.baseline_window_seconds[0] >= self.baseline_window_seconds[1]:
            raise ValueError("ERP baseline window must increase")
        start, end = self.epoch_window_seconds
        if self.baseline_window_seconds[0] < start or self.baseline_window_seconds[1] > end:
            raise ValueError("ERP baseline window is outside the epoch window")
        for name, component in self.components.items():
            if component.time_window_seconds[0] < start or component.time_window_seconds[1] > end:
                raise ValueError(f"ERP component {name} is outside the epoch window")
        if any(time < start or time > end for time in self.topography_times_seconds):
            raise ValueError("ERP topography time is outside the epoch window")
        return self


class TfrBandConfig(ParadigmModel):
    frequency_hz: tuple[float, float]

    @model_validator(mode="after")
    def validate_frequency(self) -> Self:
        if self.frequency_hz[0] <= 0 or self.frequency_hz[0] >= self.frequency_hz[1]:
            raise ValueError("TFR band frequencies must be positive and increase")
        return self


class TfrConfig(ParadigmModel):
    conditions: list[str]
    channels: list[str] = Field(min_length=1)
    frequency_hz: tuple[float, float]
    epoch_window_seconds: tuple[float, float]
    baseline_window_seconds: tuple[float, float]
    summary_window_seconds: tuple[float, float]
    cycles: tuple[float, float]
    bands: dict[str, TfrBandConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        if self.frequency_hz[0] <= 0 or self.frequency_hz[0] >= self.frequency_hz[1]:
            raise ValueError("TFR frequency range must be positive and increase")
        if self.epoch_window_seconds[0] >= self.epoch_window_seconds[1]:
            raise ValueError("TFR epoch window must increase")
        if self.baseline_window_seconds[0] >= self.baseline_window_seconds[1]:
            raise ValueError("TFR baseline window must increase")
        if self.summary_window_seconds[0] >= self.summary_window_seconds[1]:
            raise ValueError("TFR summary window must increase")
        epoch_start, epoch_end = self.epoch_window_seconds
        for label, window in (
            ("baseline", self.baseline_window_seconds),
            ("summary", self.summary_window_seconds),
        ):
            if window[0] < epoch_start or window[1] > epoch_end:
                raise ValueError(f"TFR {label} window is outside the epoch window")
        if self.cycles[0] <= 0 or self.cycles[1] < 0:
            raise ValueError("TFR cycles must contain a positive start and non-negative factor")
        for name, band in self.bands.items():
            if (
                band.frequency_hz[0] < self.frequency_hz[0]
                or band.frequency_hz[1] > self.frequency_hz[1]
            ):
                raise ValueError(f"TFR band {name} is outside the configured frequency range")
        return self


class ParadigmConfig(ParadigmModel):
    paradigm_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2_000)
    events: dict[str, str] = Field(min_length=1)
    conditions: dict[str, ParadigmCondition] = Field(min_length=1)
    responses: ParadigmResponses = Field(default_factory=ParadigmResponses)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    erp: ErpConfig
    tfr: TfrConfig

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        known_events = set(self.events)
        used_events: set[str] = set()
        reference_roles = []
        for condition_id, condition in self.conditions.items():
            unknown = set(condition.event_codes) - known_events
            if unknown:
                raise ValueError(
                    f"Condition {condition_id} references unknown event codes: {sorted(unknown)}"
                )
            overlap = used_events & set(condition.event_codes)
            if overlap:
                raise ValueError(f"Event codes belong to multiple conditions: {sorted(overlap)}")
            used_events.update(condition.event_codes)
            if condition.role == "reference":
                reference_roles.append(condition_id)
        if (
            self.erp.reference_condition is not None
            and self.erp.reference_condition not in self.conditions
        ):
            raise ValueError("ERP reference condition is not defined")
        unknown_erp = set(self.erp.conditions) - set(self.conditions)
        if unknown_erp:
            raise ValueError(f"ERP references unknown conditions: {sorted(unknown_erp)}")
        if (
            self.erp.reference_condition is not None
            and self.erp.reference_condition not in self.erp.conditions
        ):
            raise ValueError("ERP reference condition is not enabled for analysis")
        if (
            reference_roles
            and self.erp.reference_condition is not None
            and self.erp.reference_condition not in reference_roles
        ):
            raise ValueError("ERP reference condition conflicts with condition roles")
        response_events = {
            *self.responses.correct,
            *self.responses.incorrect,
            *self.responses.boundary,
            *self.recording.block_boundary_events,
        }
        unknown_responses = response_events - known_events - {"boundary"}
        if unknown_responses:
            raise ValueError(
                f"Responses reference unknown event codes: {sorted(unknown_responses)}"
            )
        unknown_tfr = set(self.tfr.conditions) - set(self.conditions)
        if unknown_tfr:
            raise ValueError(f"TFR references unknown conditions: {sorted(unknown_tfr)}")
        for aggregate, members in self.erp.aggregates.items():
            unknown_members = set(members) - set(self.conditions)
            if unknown_members:
                raise ValueError(
                    f"ERP aggregate {aggregate} references unknown conditions: "
                    f"{sorted(unknown_members)}"
                )
        return self

    @property
    def event_to_condition(self) -> dict[str, str]:
        return {
            code: condition_id
            for condition_id, condition in self.conditions.items()
            for code in condition.event_codes
        }

    @property
    def analysis_event_codes(self) -> list[str]:
        return [code for condition in self.conditions.values() for code in condition.event_codes]

    @property
    def config_hash(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ParadigmRegistry:
    """Load every paradigm once at startup and expose immutable validated models."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._items: dict[str, ParadigmConfig] = {}
        if not directory.is_dir():
            raise ValueError(f"Paradigm directory does not exist: {directory}")
        for path in sorted(directory.glob("*.json")):
            try:
                config = ParadigmConfig.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Invalid paradigm configuration {path.name}: {exc}") from exc
            if config.paradigm_id in self._items:
                raise ValueError(f"Duplicate paradigm id: {config.paradigm_id}")
            self._items[config.paradigm_id] = config
        if not self._items:
            raise ValueError(f"No paradigm configurations found in {directory}")

    def get(self, paradigm_id: str) -> ParadigmConfig:
        try:
            return self._items[paradigm_id]
        except KeyError as exc:
            raise KeyError(f"Unknown EEG paradigm: {paradigm_id}") from exc

    def list(self) -> list[ParadigmConfig]:
        return list(self._items.values())


def default_paradigm_registry() -> ParadigmRegistry:
    return ParadigmRegistry(Path(__file__).resolve().parents[2] / "config" / "paradigms")
