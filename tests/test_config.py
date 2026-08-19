from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from eeg_agent.config import Settings, discover_matlab_executable


def test_matlab_executable_is_discovered_from_path(monkeypatch: pytest.MonkeyPatch) -> None:
    discovered = Path("C:/Program Files/MATLAB/R2025b/bin/matlab.exe")
    monkeypatch.setattr(shutil, "which", lambda name: str(discovered))

    assert discover_matlab_executable() == discovered


def test_matlab_executable_environment_variable_overrides_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured = Path("D:/MATLAB/bin/matlab.exe")
    monkeypatch.setenv("EEG_AGENT_MATLAB_EXECUTABLE", str(configured))
    monkeypatch.setattr(shutil, "which", lambda name: "C:/PATH/matlab.exe")

    settings = Settings(_env_file=None)

    assert settings.matlab_executable == configured


@pytest.mark.parametrize("variable", ["ICA_RESAMPLE_RATE", "EEG_AGENT_ICA_RESAMPLE_RATE"])
def test_ica_resample_rate_can_be_configured(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
) -> None:
    monkeypatch.setenv(variable, "500")

    settings = Settings(_env_file=None)

    assert settings.ica_resample_rate == 500
