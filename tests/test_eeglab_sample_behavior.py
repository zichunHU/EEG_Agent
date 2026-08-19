"""Regression coverage for the repository's EEGLAB tutorial recording."""

from __future__ import annotations

from pathlib import Path

import pytest
from scipy.io import savemat  # type: ignore[import-untyped]

from eeg_agent.paradigms import default_paradigm_registry
from eeg_agent.tools.analysis import (
    BehaviorInput,
    _behavior_rows,
    _behavior_summary,
)
from eeg_agent.workspace import WorkspaceError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sample_set() -> Path:
    matches = list(PROJECT_ROOT.glob("*/01eeglab_sample_data/data/eeglab_data.set"))
    if not matches:
        pytest.skip("EEGLAB tutorial fixture is not available")
    assert len(matches) == 1
    return matches[0]


def test_eeglab_tutorial_behavior_uses_complete_continuous_event_stream() -> None:
    source = _sample_set()
    paradigm = default_paradigm_registry().get("selective-visual-attention")
    request = BehaviorInput(
        path=str(source),
        ui_events=["square"],
        correct_response="rt",
        bootstrap_iterations=100,
    )

    rows = _behavior_rows(source, request, paradigm)
    result = _behavior_summary(rows, request, paradigm)
    target = result["conditions"]["target"]

    assert result["total_trials"] == 80
    assert target["responses"] == 74
    assert target["excluded"] == 6
    assert target["accuracy"] == pytest.approx(0.925)
    assert target["response_rate"] == pytest.approx(0.925)
    assert target["accuracy_interpretation"] == "response_proportion_no_incorrect_marker_configured"
    assert target["rt_mean_ms"] == pytest.approx(417.826, abs=0.01)
    assert [index for index, row in enumerate(rows, start=1) if row["response"] is None] == [
        1,
        4,
        27,
        46,
        71,
        76,
    ]


def test_behavior_rejects_epoched_set_without_response_metadata(tmp_path: Path) -> None:
    source = tmp_path / "epochs.set"
    savemat(
        source,
        {
            "trials": 3,
            "epoch": [
                {"eventtype": ["square", "rt"]},
                {"eventtype": ["square", "rt"]},
                {"eventtype": ["square"]},
            ],
        },
    )
    paradigm = default_paradigm_registry().get("selective-visual-attention")

    with pytest.raises(WorkspaceError, match="parent continuous ICA-clean Dataset Version"):
        _behavior_rows(source, BehaviorInput(path=str(source)), paradigm)


def test_attention_epochs_are_configured_to_preserve_response_metadata() -> None:
    paradigm = default_paradigm_registry().get("selective-visual-attention")

    assert paradigm.responses.correct == ["rt"]
    assert paradigm.responses.attach_to_condition_epochs is True
