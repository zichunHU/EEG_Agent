"""Harness-facing integration boundary for the independent RAG subsystem.

Modules are intentionally not imported eagerly.  This keeps policy-only users
(such as the Agent model layer) free of RAG service and Harness tool side
effects, while the composition root imports the concrete adapters explicitly.
"""
