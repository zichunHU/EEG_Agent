"""Contract checks for the repository's real sub03-ui BrainVision fixture."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from scipy.io import savemat  # type: ignore[import-untyped]

from eeg_agent.paradigms import default_paradigm_registry, normalize_event_code
from eeg_agent.tools.analysis import BehaviorInput, _behavior_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "测试用例及结果" / "02personal_sub04" / "data"


def _markers() -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    text = (FIXTURE / "sub04.vmrk").read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        match = re.match(r"Mk\d+=([^,]*),([^,]*),(\d+),", line)
        if match is None:
            continue
        kind, raw_code, latency = match.groups()
        code = "boundary" if kind == "New Segment" else normalize_event_code(raw_code)
        rows.append((code, int(latency)))
    return rows


def test_real_sub04_fixture_matches_sub03_ui_paradigm() -> None:
    paradigm = default_paradigm_registry().get("sub03-ui")
    markers = _markers()
    counts = Counter(code for code, _ in markers)

    assert (FIXTURE / "sub04.eeg").stat().st_size == 177_402_400
    assert counts == {
        "boundary": 3,
        "11": 239,
        "12": 240,
        "21": 48,
        "22": 48,
        "23": 48,
        "24": 48,
        "25": 48,
        "201": 205,
        "202": 35,
    }
    assert set(paradigm.analysis_event_codes) == {"21", "22", "23", "24", "25"}
    assert paradigm.responses.correct == ["201"]
    assert paradigm.responses.incorrect == ["202"]
    assert paradigm.responses.attach_to_condition_epochs is True
    assert paradigm.recording.crop_after_balanced_block is False


def test_real_sub04_fixture_pairs_every_condition_with_one_response() -> None:
    paradigm = default_paradigm_registry().get("sub03-ui")
    markers = _markers()
    conditions = set(paradigm.analysis_event_codes)
    responses = {*paradigm.responses.correct, *paradigm.responses.incorrect}
    boundaries = set(paradigm.responses.boundary)
    trials: list[tuple[str, str, float]] = []

    for index, (condition, latency) in enumerate(markers):
        if condition not in conditions:
            continue
        response = ""
        response_latency = 0
        for later_code, later_latency in markers[index + 1 :]:
            if later_code in conditions or later_code in boundaries:
                break
            if later_code in responses:
                response = later_code
                response_latency = later_latency
                break
        trials.append((condition, response, (response_latency - latency) * 2.0))

    assert len(trials) == 240
    assert all(response in responses for _, response, _ in trials)
    assert Counter(condition for condition, _, _ in trials) == dict.fromkeys(conditions, 48)
    assert Counter(response for _, response, _ in trials) == {"201": 205, "202": 35}
    assert min(rt for _, _, rt in trials) > 0
    assert max(rt for _, _, rt in trials) < 11_000


def test_behavior_analysis_pairs_real_sub04_fixture_without_false_missing_responses() -> None:
    paradigm = default_paradigm_registry().get("sub03-ui")
    source = FIXTURE / "sub04.vhdr"
    rows = _behavior_rows(source, BehaviorInput(path=str(source)), paradigm)

    assert len(rows) == 240
    assert all(row["response"] in {"201", "202"} for row in rows)
    assert all(row["exclusion_reason"] is None for row in rows)


def test_behavior_analysis_uses_response_metadata_from_real_epoched_fixture(
    tmp_path: Path,
) -> None:
    isolated = tmp_path / "epochs.set"
    epochs = [
        {
            "condition_code": condition,
            "response_code": response,
            "response": "correct_response" if response == "201" else "incorrect_response",
            "rt_ms": rt_ms,
        }
        for condition, response, rt_ms in (
            ("21", "201", 750.0),
            ("22", "202", 10480.0),
        )
    ]
    savemat(isolated, {"epoch": epochs})
    paradigm = default_paradigm_registry().get("sub03-ui")

    rows = _behavior_rows(isolated, BehaviorInput(path=str(isolated)), paradigm)

    assert len(rows) == 2
    assert Counter(row["response"] for row in rows) == {"201": 1, "202": 1}
    assert all(row["exclusion_reason"] is None for row in rows)
    assert min(float(row["rt_ms"]) for row in rows) > 0
