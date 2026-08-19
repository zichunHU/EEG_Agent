"""Minimal standard-library logging configuration."""

from __future__ import annotations

import logging


def configure_logging(level: str) -> None:
    """Configure service logging without serializing settings or secrets."""

    resolved = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("rag.api").setLevel(resolved)
