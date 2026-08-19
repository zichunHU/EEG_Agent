"""Console entrypoint for the RAG sidecar."""

from __future__ import annotations

import uvicorn

from rag.api.config import get_api_settings


def main() -> None:
    settings = get_api_settings()
    uvicorn.run(
        "rag.api.app:app",
        host=settings.host,
        port=settings.port,
        workers=1,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
