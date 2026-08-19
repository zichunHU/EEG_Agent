"""Read-only HTTP sidecar for the EEG literature RAG service."""

from rag.api.app import create_app

__all__ = ["create_app"]
