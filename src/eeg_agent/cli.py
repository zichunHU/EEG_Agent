"""Command-line entrypoints for local diagnosis and serving."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from typing import Any

from eeg_agent.config import Settings, get_settings
from eeg_agent.tools.matlab import clean_rawdata_root_is_supported

_PREPROCESS_RUNTIME_PROBE = (
    "addpath(getenv('EEG_AGENT_EEGLAB_ROOT')); eeglab('nogui'); "
    "addpath(genpath(getenv('EEG_AGENT_CLEANRAWDATA_ROOT'))); "
    "assert(exist('pop_eegfiltnew', 'file') == 2); "
    "assert(exist('pop_clean_rawdata', 'file') == 2); "
    "assert(license('test', 'Signal_Toolbox'));"
)


def preprocessing_runtime_ready(settings: Settings) -> bool:
    """Probe only fixed MATLAB dependencies; never load user data or evaluate user input."""

    if not (
        settings.matlab_executable.is_file()
        and settings.eeglab_root
        and (settings.eeglab_root / "eeglab.m").is_file()
        and clean_rawdata_root_is_supported(settings.clean_rawdata_root)
    ):
        return False
    environment = os.environ.copy()
    environment.update(
        {
            "EEG_AGENT_EEGLAB_ROOT": str(settings.eeglab_root),
            "EEG_AGENT_CLEANRAWDATA_ROOT": str(settings.clean_rawdata_root),
        }
    )
    try:
        result = subprocess.run(  # noqa: S603 -- fixed argv; executable is local admin configuration
            [str(settings.matlab_executable), "-batch", _PREPROCESS_RUNTIME_PROBE],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=environment,
            timeout=min(settings.matlab_timeout_seconds, 30),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def doctor_report(settings: Settings) -> dict[str, Any]:
    checks = {
        "matlab_executable": settings.matlab_executable.is_file(),
        "eeglab_root": bool(settings.eeglab_root and (settings.eeglab_root / "eeglab.m").is_file()),
        "matlab_entrypoint": (
            settings.matlab_scripts_dir / "eeg_agent_inspect_from_env.m"
        ).is_file(),
        "matlab_preprocess_entrypoint": (
            settings.matlab_scripts_dir / "eeg_agent_preprocess_continuous_from_env.m"
        ).is_file(),
        "clean_rawdata_root": clean_rawdata_root_is_supported(settings.clean_rawdata_root),
        "matlab_preprocess_runtime": preprocessing_runtime_ready(settings),
        "skills_directory": settings.skills_dir.is_dir(),
        "model_configuration": settings.model_provider == "mock"
        or bool(
            settings.model_base_url
            and settings.model_name
            and settings.model_api_key
            and settings.model_api_key.get_secret_value()
        ),
    }
    return {"ok": all(checks.values()), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(prog="eeg-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="Check model, skills, MATLAB, and EEGLAB")
    doctor.add_argument("--json", action="store_true", dest="as_json")
    subparsers.add_parser("serve", help="Start the local FastAPI server")
    args = parser.parse_args()
    settings = get_settings()

    if args.command == "doctor":
        report = doctor_report(settings)
        if args.as_json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            for name, passed in report["checks"].items():
                print(f"{'OK' if passed else 'MISSING':7} {name}")
        raise SystemExit(0 if report["ok"] else 1)

    import uvicorn

    uvicorn.run(
        "eeg_agent.api.app:app",
        host=settings.host,
        port=settings.port,
        workers=1,
    )
