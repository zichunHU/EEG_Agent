# EEG Agent Web Harness v0.1 specification

- Deliver one canonical local single-user FastAPI + React project managed by uv and pnpm.
- Preserve the old implementations and Claude Code snapshot as non-runtime references.
- Use a provider-neutral OpenAI-compatible model client with a deterministic Mock.
- Persist and stream the planner, permission, tool, observation, and verifier lifecycle.
- Load five project-local Web Agent Skills progressively; never install global Skills.
- Support three paths: MATLAB/EEGLAB metadata inspection for SET/BrainVision, deterministic parsing of
  existing result tables, and the single audited `continuous-qc-v1` continuous-data preprocessing profile.
- MATLAB may execute only audited project scripts. Inspection requires confirmation; preprocessing requires
  a successful same-input inspection and a fresh confirmation for every execution.
- Preprocessing must write immutable derived SET/FDT, QC and provenance Artifacts and never modify uploads;
  ASR, time-window rejection, ICA, epoching, ERP and time-frequency analysis remain out of scope.
- Produce JSON evidence/metadata and a Markdown report Artifact.
- Expose RAG, vision, PDF, and fine-tuning as explicitly unavailable capabilities.
- Keep at least 90% Python coverage and pass Ruff, strict MyPy, Pytest, and the frontend production build.
