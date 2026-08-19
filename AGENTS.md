# AGENTS.md

## Project overview

EEG Agent is a local, controlled EEG-analysis workbench. The Python backend uses FastAPI and a persistent run engine; the React/TypeScript frontend uses Vite. EEG processing crosses a tightly audited MATLAB/EEGLAB boundary, and the optional RAG subsystem supplies read-only literature evidence.

Use the domain vocabulary in `CONTEXT.md`: Run, Skill, Tool, Observation, Artifact, Evidence Fact, Capability, Preprocessing Profile, and Derived Dataset Version. Do not replace these terms with the discouraged aliases listed there.

## Repository map

- `src/eeg_agent/`: backend API, runtime, domain models, storage, permissions, and tools.
- `src/rag/`: RAG service and its `integration/` boundary with the agent.
- `frontend/`: React 18 + TypeScript client and colocated Vitest tests.
- `matlab/`: fixed, audited MATLAB action entry points; never generate arbitrary MATLAB from model input.
- `skills/`: project runtime skills consumed by EEG Agent, not Codex skills.
- `tests/`: Python tests; `config/paradigms/` contains paradigm definitions.
- `docs/architecture.md` and `docs/adr/`: architecture and design constraints.
- `.data/`: runtime state and generated data. Treat it as user/runtime data, not source.

## Setup and common commands

Requires Python 3.12, `uv`, Node.js, and `pnpm`.

```bash
uv sync --all-groups
pnpm --dir frontend install --frozen-lockfile
uv run eeg-agent serve
pnpm --dir frontend dev
```

Backend tests include a 90% branch-coverage gate by default. During focused iteration, `--no-cov` is acceptable; run the full gate before handing off broad changes.

```bash
uv run pytest tests/test_relevant_file.py --no-cov -q
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv lock --check
pnpm --dir frontend test
pnpm --dir frontend build
```

MATLAB tests marked `matlab` require a licensed, explicitly configured local installation and must not be assumed available. Do not install or update MATLAB, EEGLAB, or plugins automatically.

## Implementation conventions

- Python is 3.12, strictly typed with mypy, formatted/linted by Ruff, and limited to 100 columns.
- Add or update focused tests for behavioral changes. Frontend tests are colocated as `*.test.ts` or `*.test.tsx`.
- Preserve async boundaries in API, storage, runtime, and tool code; avoid blocking work in the event loop.
- Keep Pydantic/domain validation at trust boundaries. Uploaded files and model output are untrusted.
- Preserve run-local provenance: artifacts are immutable/versioned, derived datasets never overwrite raw uploads, and hashes/parent version links must remain valid.
- Respect permission and scientific-review gates. Do not bypass approval, proposal-hash, parent-version, source-type, or cross-run checks to make a flow pass.
- Keep the runtime tool surface fixed and schema-driven. Skills guide behavior but do not themselves perform side effects.
- Never expose API keys, prompts, raw model output, or sensitive evidence in API responses, logs, fixtures, or commits.
- Avoid editing generated/cache content such as `.data/`, `frontend/dist/`, `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, and `.ruff_cache/` unless the task explicitly concerns it.
- The legacy portions of `src/rag/` are excluded from Ruff and strict mypy; `src/rag/integration/` is not. Match the validation scope configured in `pyproject.toml`.

## Change guidance

Read the relevant API/runtime/storage code and its tests together before changing state transitions. Run state is persisted and resumable; pending permissions, user input, and four scientific review gates intentionally stop execution.

For frontend/API changes, keep `frontend/src/api.ts`, backend schemas/routes, and tests synchronized. Development API traffic is proxied to `127.0.0.1:8010`; production serves `frontend/dist` from FastAPI.

For MATLAB changes, retain fixed action entry points, validated JSON inputs, staging isolation, atomic artifact publication, and source-package hash verification. User-controlled paths or names must never be interpolated into MATLAB expressions.

For RAG changes, preserve its read-only evidence role, per-run call budgets, failure transparency, citation provenance, and the separation between raw evidence and report-safe projections.

## Before completion

Run the narrowest relevant tests first, then checks proportional to the change. Report any checks not run and why. Do not modify unrelated user changes or runtime data.
