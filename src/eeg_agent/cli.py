"""Command-line entrypoints for local diagnosis and serving."""

from __future__ import annotations

import argparse
import json
from typing import Any

from eeg_agent.config import Settings, get_settings


def doctor_report(settings: Settings) -> dict[str, Any]:
    checks = {
        "matlab_executable": settings.matlab_executable.is_file(),
        "eeglab_root": bool(settings.eeglab_root and (settings.eeglab_root / "eeglab.m").is_file()),
        "matlab_entrypoint": (
            settings.matlab_scripts_dir / "eeg_agent_inspect_from_env.m"
        ).is_file(),
        "skills_directory": settings.skills_dir.is_dir(),
        "model_configuration": settings.model_provider == "mock"
        or bool(settings.model_base_url and settings.model_name),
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
