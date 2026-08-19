"""Probe the active planner against an existing Run without mutating Run state."""

from __future__ import annotations

import argparse

from fastapi.testclient import TestClient

from eeg_agent.api.app import create_app
from eeg_agent.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    app = create_app(get_settings())
    with TestClient(app) as client:
        container = app.state.container
        context = client.portal.call(container.engine._model_context, args.run_id)
        print(
            f"context_steps={len(context.steps)};"
            f"versions={len(context.dataset_versions)};"
            f"reviews={len(context.reviews)};"
            f"visuals={len(context.visual_inputs)}"
        )
        try:
            decision = client.portal.call(container.model.plan, context)
        except Exception as exc:
            cause = exc.__cause__
            print(
                f"planner_error={type(exc).__name__}:{exc};"
                f"cause={type(cause).__name__ if cause else 'none'}:{cause or ''}"
            )
            raise
        print(f"planner_decision={decision.model_dump_json()}")


if __name__ == "__main__":
    main()
