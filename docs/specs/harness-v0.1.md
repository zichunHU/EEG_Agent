# EEG Agent Web Harness v0.1 specification

- Deliver one canonical local single-user FastAPI + React project managed by uv and pnpm.
- Preserve the old implementations and Claude Code snapshot as non-runtime references.
- Use a provider-neutral OpenAI-compatible model client with a deterministic Mock.
- Persist and stream the planner, permission, tool, observation, and verifier lifecycle.
- Load four project-local Web Agent Skills progressively; never install global Skills.
- Support two paths: MATLAB/EEGLAB metadata inspection for SET/BrainVision, and deterministic parsing of existing result tables.
- MATLAB may execute only an audited project script and must require first-call permission.
- Produce JSON evidence/metadata and a Markdown report Artifact.
- Expose RAG, vision, PDF, and fine-tuning as explicitly unavailable capabilities.
- Keep at least 90% Python coverage and pass Ruff, strict MyPy, Pytest, and the frontend production build.

