# EEG Agent frontend

React + TypeScript + Vite client for the persistent EEG Agent API.

```bash
pnpm install --frozen-lockfile
pnpm dev
pnpm build
```

The development server runs on port 5173 and proxies `/api` to
`http://127.0.0.1:8010`. The production build is written to `dist/`; when that
directory exists, the FastAPI application serves it at `/`.
