import sys
from pathlib import Path

import pytest

import eeg_agent.cli as cli
from eeg_agent.cli import doctor_report
from eeg_agent.config import Settings


def test_doctor_reports_project_runtime_dependencies(tmp_path: Path) -> None:
    matlab = tmp_path / "matlab"
    matlab.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    matlab.chmod(0o755)
    eeglab = tmp_path / "eeglab"
    eeglab.mkdir()
    (eeglab / "eeglab.m").write_text("% fake", encoding="utf-8")
    clean_rawdata = tmp_path / "clean_rawdata"
    clean_rawdata.mkdir()
    (clean_rawdata / "pop_clean_rawdata.m").write_text("% fake", encoding="utf-8")
    (clean_rawdata / "eegplugin_clean_rawdata.m").write_text("vers = '2.91';\n", encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "eeg_agent_inspect_from_env.m").write_text("% fake", encoding="utf-8")
    skills = tmp_path / "skills"
    skills.mkdir()
    settings = Settings(
        data_dir=tmp_path / ".data",
        model_provider="mock",
        matlab_executable=matlab,
        eeglab_root=eeglab,
        clean_rawdata_root=clean_rawdata,
    )

    report = doctor_report(settings)

    assert report["ok"] is True
    assert report["checks"] == {
        "matlab_executable": True,
        "eeglab_root": True,
        "matlab_entrypoint": True,
        "matlab_preprocess_entrypoint": True,
        "clean_rawdata_root": True,
        "matlab_preprocess_runtime": True,
        "skills_directory": True,
        "model_configuration": True,
    }


def test_doctor_cli_prints_json_and_returns_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    matlab = tmp_path / "matlab"
    matlab.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    matlab.chmod(0o755)
    eeglab = tmp_path / "eeglab"
    eeglab.mkdir()
    (eeglab / "eeglab.m").write_text("% fake", encoding="utf-8")
    clean_rawdata = tmp_path / "clean_rawdata"
    clean_rawdata.mkdir()
    (clean_rawdata / "pop_clean_rawdata.m").write_text("% fake", encoding="utf-8")
    (clean_rawdata / "eegplugin_clean_rawdata.m").write_text("vers = '2.91';\n", encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "eeg_agent_inspect_from_env.m").write_text("% fake", encoding="utf-8")
    skills = tmp_path / "skills"
    skills.mkdir()
    settings = Settings(
        model_provider="mock",
        matlab_executable=matlab,
        eeglab_root=eeglab,
        clean_rawdata_root=clean_rawdata,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["eeg-agent", "doctor", "--json"])

    with pytest.raises(SystemExit, match="0"):
        cli.main()

    assert '"ok": true' in capsys.readouterr().out


def test_serve_cli_uses_single_local_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(host="127.0.0.1", port=8123, data_dir=tmp_path)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["eeg-agent", "serve"])
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append({"app": app, **kwargs}))

    cli.main()

    assert calls == [
        {"app": "eeg_agent.api.app:app", "host": "127.0.0.1", "port": 8123, "workers": 1}
    ]
